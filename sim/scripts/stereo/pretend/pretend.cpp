/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * TWO CAMERAS THAT ARE NOT THERE, for libcamera to be built with (build.sh),
 * so that capture.py can be tried through the real Picamera2 and the real
 * libcamera on a computer that has no camera.
 *
 * What a Raspberry Pi's own does is followed wherever capture.py could tell
 * the difference: an IMX219's modes and an IMX708's, the controls there are,
 * pictures that come at the sensor's own pace whoever asks for them, an
 * exposure that is had two pictures after it was asked for, clocks that run a
 * little fast or slow, a cable that comes loose, and two cameras kept in step
 * the way its sync.cpp does it: by messages to a multicast address, one every
 * thirty pictures.
 *
 * What there is to see and to go wrong is told it by files in $PRETEND, looked
 * at for every picture:
 *
 *   model          imx219, which it is without, or imx708
 *   0.y, 1.y       what is before each connector's camera: grey, as many bytes as the mode has pixels
 *   light          how bright it is; 1 without
 *   ppm0, ppm1     how much too slowly each one's clock runs, millionths
 *   stuck0, stuck1 its cable is loose
 *   gone0, gone1   it was not there when the computer started
 */

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <condition_variable>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <map>
#include <math.h>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <set>
#include <string.h>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#include <libcamera/base/log.h>
#include <libcamera/base/signal.h>
#include <libcamera/base/thread.h>

#include <libcamera/control_ids.h>
#include <libcamera/controls.h>
#include <libcamera/formats.h>
#include <libcamera/property_ids.h>

#include "libcamera/internal/camera.h"
#include "libcamera/internal/formats.h"
#include "libcamera/internal/framebuffer.h"
#include "libcamera/internal/mapped_framebuffer.h"
#include "libcamera/internal/pipeline_handler.h"
#include "libcamera/internal/request.h"

namespace libcamera {

LOG_DEFINE_CATEGORY(Pretend)

namespace {

std::string at(const std::string &name)
{
	const char *dir = getenv("PRETEND");
	return std::string(dir ? dir : "/tmp/pretend") + "/" + name;
}

bool there(const std::string &name)
{
	struct stat s;
	return !stat(at(name).c_str(), &s);
}

template<typename T>
T told(const std::string &name, T otherwise)
{
	std::ifstream f(at(name));
	T v;
	return f >> v ? v : otherwise;
}

int64_t now()
{
	struct timespec t;
	clock_gettime(CLOCK_BOOTTIME, &t);
	return t.tv_sec * 1000000000LL + t.tv_nsec;
}

struct Mode {
	Size size;
	int64_t frame; /* us, the shortest, which is about what its lines take to read out */
};

const std::vector<Mode> kImx219{ { { 640, 480 }, 9678 }, { { 1640, 1232 }, 23895 }, { { 1920, 1080 }, 21022 }, { { 3280, 2464 }, 47192 } };
const std::vector<Mode> kImx708{ { { 1536, 864 }, 8324 }, { { 2304, 1296 }, 17848 }, { { 4608, 2592 }, 69686 } };

/* ---------------------------------------------------------------- in step */
class Sync
{
public:
	~Sync()
	{
		if (socket_ >= 0)
			close(socket_);
	}

	void obey(const ControlList &c)
	{
		if (auto m = c.get(controls::rpi::SyncMode); m && *m != mode_) {
			mode_ = *m;
			frames_ = 0;
			seen_ = ready_ = false;
		}
		if (auto n = c.get(controls::rpi::SyncFrames); n && *n > 0)
			readyFrame_ = *n;
	}

	/* A picture begun at t ns, of `frame` us: by how many us the next is to be hurried. */
	int64_t step(int64_t t, int64_t frame, ControlList &said)
	{
		if (mode_ == controls::rpi::SyncModeOff)
			return 0;
		if (socket_ < 0)
			open();

		int64_t hurry = 0;
		std::optional<int64_t> timer;
		t /= 1000;
		if (mode_ == controls::rpi::SyncModeServer) {
			timer = (readyFrame_ - frames_) * frame;
			if (frames_ % 30 == 0) {
				Packet p{ static_cast<uint32_t>(frame), t, t, t + *timer, t + *timer };
				if (sendto(socket_, &p, sizeof(p), 0, reinterpret_cast<const sockaddr *>(&addr_), sizeof(addr_)) < 0)
					LOG(Pretend, Error) << "Send error! " << strerror(errno);
			}
		} else {
			Packet p;
			bool heard = false;
			while (socket_ >= 0 && recv(socket_, &p, sizeof(p), 0) == static_cast<ssize_t>(sizeof(p)))
				heard = seen_ = true;
			if (heard) {
				int64_t late = t - p.systemFrame;
				late -= static_cast<int64_t>(floor(static_cast<double>(late) / frame + 0.5)) * frame;
				hurry = std::abs(late) < 50 ? 0 : late;
				readyAt_ = p.systemReady;
			}
			if (seen_)
				timer = readyAt_ - t;
		}
		frames_++;

		ready_ |= timer && *timer < frame / 2;
		said.set(controls::rpi::SyncReady, ready_);
		if (timer)
			said.set(controls::rpi::SyncTimer, *timer);
		return hurry;
	}

private:
	struct Packet {
		uint32_t frameDuration;
		int64_t systemFrame, wallFrame, systemReady, wallReady;
	};

	void open()
	{
		socket_ = socket(AF_INET, SOCK_DGRAM, 0);
		addr_ = {};
		addr_.sin_family = AF_INET;
		addr_.sin_port = htons(10000);
		if (mode_ == controls::rpi::SyncModeServer) {
			addr_.sin_addr.s_addr = inet_addr("239.255.255.250");
			return;
		}
		int en = 1;
		struct ip_mreq group = {};
		group.imr_multiaddr.s_addr = inet_addr("239.255.255.250");
		group.imr_interface.s_addr = htonl(INADDR_ANY);
		addr_.sin_addr.s_addr = htonl(INADDR_ANY);
		fcntl(socket_, F_SETFL, fcntl(socket_, F_GETFL, 0) | O_NONBLOCK);
		if (setsockopt(socket_, SOL_SOCKET, SO_REUSEADDR, &en, sizeof(en)) < 0 ||
		    bind(socket_, reinterpret_cast<const sockaddr *>(&addr_), sizeof(addr_)) < 0 ||
		    setsockopt(socket_, IPPROTO_IP, IP_ADD_MEMBERSHIP, &group, sizeof(group)) < 0) {
			LOG(Pretend, Error) << "Unable to set socket options: " << strerror(errno);
			close(socket_);
			socket_ = -1;
		}
	}

	int mode_ = controls::rpi::SyncModeOff;
	int socket_ = -1;
	struct sockaddr_in addr_;
	int64_t frames_ = 0, readyFrame_ = 1000, readyAt_ = 0;
	bool seen_ = false, ready_ = false;
};

} /* namespace */

/* ---------------------------------------------------------------- a camera */
class PretendCamera : public Camera::Private, public Thread
{
public:
	PretendCamera(PipelineHandler *pipe, unsigned int number, const std::string &model)
		: Camera::Private(pipe), Thread("Pretend"), modes_(model == "imx708" ? kImx708 : kImx219), number_(std::to_string(number)),
		  focuses_(model == "imx708")
	{
		properties_.set(properties::Model, model);
		properties_.set(properties::Location, properties::CameraLocationExternal);
		properties_.set(properties::Rotation, 180);
		properties_.set(properties::PixelArraySize, modes_.back().size);
		properties_.set(properties::PixelArrayActiveAreas, { Rectangle(modes_.back().size) });
		properties_.set(properties::ScalerCropMaximum, Rectangle{});
		properties_.set(properties::draft::ColorFilterArrangement, properties::draft::RGGB);
		setMode(modes_.back());
	}

	void setMode(const Mode &mode)
	{
		mode_ = mode;
		const Rectangle whole(mode.size);
		ControlInfoMap::Map map{
			{ &controls::ExposureTimeMode, ControlInfo({ { ControlValue(controls::ExposureTimeModeAuto), ControlValue(controls::ExposureTimeModeManual) } },
								   ControlValue(controls::ExposureTimeModeAuto)) },
			{ &controls::ExposureTime, ControlInfo(75, 11766829, 20000) },
			{ &controls::AnalogueGainMode, ControlInfo({ { ControlValue(controls::AnalogueGainModeAuto), ControlValue(controls::AnalogueGainModeManual) } },
								   ControlValue(controls::AnalogueGainModeAuto)) },
			{ &controls::AnalogueGain, ControlInfo(1.0f, 10.6667f, 1.0f) },
			{ &controls::AeEnable, ControlInfo(false, true, true) },
			{ &controls::AeMeteringMode, ControlInfo(controls::AeMeteringModeValues) },
			{ &controls::AeConstraintMode, ControlInfo(controls::AeConstraintModeValues) },
			{ &controls::AeExposureMode, ControlInfo(controls::AeExposureModeValues) },
			{ &controls::ExposureValue, ControlInfo(-8.0f, 8.0f, 0.0f) },
			{ &controls::Brightness, ControlInfo(-1.0f, 1.0f, 0.0f) },
			{ &controls::Contrast, ControlInfo(0.0f, 32.0f, 1.0f) },
			{ &controls::Sharpness, ControlInfo(0.0f, 16.0f, 1.0f) },
			{ &controls::ScalerCrop, ControlInfo(Rectangle(0, 0, 64, 64), whole, whole) },
			{ &controls::FrameDurationLimits, ControlInfo(mode.frame, int64_t(11767556), Span<const int64_t, 2>({ mode.frame, mode.frame })) },
			{ &controls::draft::NoiseReductionMode, ControlInfo(controls::draft::NoiseReductionModeValues) },
			{ &controls::rpi::SyncMode, ControlInfo({ { ControlValue(controls::rpi::SyncModeOff), ControlValue(controls::rpi::SyncModeClient) } },
								ControlValue(controls::rpi::SyncModeOff)) },
			{ &controls::rpi::SyncFrames, ControlInfo(100, 100000, 1000) },
		};
		if (focuses_) {
			map[&controls::AfMode] = ControlInfo(controls::AfModeValues);
			map[&controls::LensPosition] = ControlInfo(0.0f, 32.0f, 1.0f);
		}
		controlInfo_ = ControlInfoMap(std::move(map), controls::controls);
	}

	void begin(const ControlList *controls)
	{
		stopped_ = failed_ = false;
		sequence_ = 0;
		shortest_ = longest_ = mode_.frame;
		autoTime_ = autoGain_ = true;
		sync_ = std::make_unique<Sync>();
		coming_.assign(2, { 20000, 1.0f });
		lens_ = 1.0f;
		if (controls)
			obey(*controls);
		start();
	}

	void end()
	{
		{
			std::unique_lock<std::mutex> lock(mutex_);
			stopped_ = true;
		}
		wake_.notify_all();
		wait();
		sync_.reset();
	}

	bool push(Request *request)
	{
		std::unique_lock<std::mutex> lock(mutex_);
		if (!failed_)
			queued_.push_back(request);
		return !failed_;
	}

	std::vector<Mode> modes_;
	Mode mode_;
	std::array<Stream, 3> streams_;
	std::deque<Request *> queued_;
	Signal<Request *> done, lost;
	const std::string number_;
	int lock_ = -1;

protected:
	/* The sensor's own clock: a picture begins when it does, and is had by whoever has asked by then. */
	void run() override
	{
		int64_t t = now() + 200000000 + now() % 100000000, stuck = 0, hurry[2] = { 0, 0 };
		for (unsigned int n = 0; until(t); n++) {
			const int64_t frame = std::max(shortest_, mode_.frame);
			const double slow = 1 + 1e-6 * told("ppm" + number_, 0.0);
			if (there("stuck" + number_)) {
				if (!stuck)
					stuck = t;
				if (t - stuck > 1000000000) { /* what the Pi's does about it, after a second without a picture */
					LOG(Pretend, Error) << "Camera frontend has timed out!";
					std::unique_lock<std::mutex> lock(mutex_);
					failed_ = true;
					for (Request *r : queued_)
						lost.emit(r);
					queued_.clear();
					return;
				}
				t += frame * 1000;
				continue;
			}
			stuck = 0;

			Request *request = nullptr;
			if (n >= 3) { /* the first few are not handed on, while the exposure is being found */
				std::unique_lock<std::mutex> lock(mutex_);
				if (!queued_.empty()) {
					request = queued_.front();
					queued_.pop_front();
				}
			}
			if (request)
				obey(request->controls());
			expose();
			ControlList said(controls::controls);
			hurry[0] = hurry[1];
			hurry[1] = sync_->step(t, frame, said);
			if (request) {
				take(request, t, frame, said);
				until(t + mode_.frame * 1000 + 12000000); /* read out, and through the ISP */
				done.emit(request);
			}
			t += static_cast<int64_t>((frame - hurry[0]) * 1000 * slow);
		}
	}

private:
	struct Exposure {
		int32_t time;
		float gain;
	};

	bool until(int64_t t)
	{
		std::unique_lock<std::mutex> lock(mutex_);
		wake_.wait_for(lock, std::chrono::nanoseconds(std::max<int64_t>(0, t - now())), [&] { return stopped_; });
		return !stopped_;
	}

	void obey(const ControlList &c)
	{
		sync_->obey(c);
		if (auto d = c.get(controls::FrameDurationLimits))
			shortest_ = std::clamp((*d)[0], mode_.frame, int64_t(11767556)), longest_ = (*d)[1];
		if (auto m = c.get(controls::ExposureTimeMode))
			autoTime_ = *m == controls::ExposureTimeModeAuto;
		if (auto m = c.get(controls::AnalogueGainMode))
			autoGain_ = *m == controls::AnalogueGainModeAuto;
		if (auto v = c.get(controls::ExposureTime))
			set_.time = *v;
		if (auto v = c.get(controls::AnalogueGain))
			set_.gain = *v;
		if (auto v = c.get(controls::LensPosition))
			lens_ = *v;
	}

	/* Towards what the light wants, 5 ms at the most before the gain goes up; or as it was told to. */
	void expose()
	{
		const Exposure last = coming_.back();
		const double want = 4000 / told("light", 1.0), next = last.time * last.gain + 0.3 * (want - last.time * last.gain);
		Exposure e{ autoTime_ ? static_cast<int32_t>(std::clamp(next, 75.0, 5000.0)) : set_.time, set_.gain };
		if (autoGain_)
			e.gain = std::clamp(next / e.time, 1.0, 10.6);
		coming_.push_back(e);
		coming_.pop_front();
	}

	void take(Request *request, int64_t t, int64_t frame, const ControlList &said)
	{
		ControlList &m = request->_d()->metadata();
		m.merge(said);
		m.set(controls::SensorTimestamp, t);
		m.set(controls::ExposureTime, coming_.front().time);
		m.set(controls::AnalogueGain, coming_.front().gain);
		m.set(controls::FrameDuration, frame);
		if (focuses_) {
			m.set(controls::LensPosition, lens_);
			m.set(controls::SensorTemperature, 41.0f); /* of the two, the one that has a thermometer */
		}

		for (auto const &[stream, buffer] : request->buffers()) {
			const StreamConfiguration &cfg = stream->configuration();
			FrameMetadata &fmd = buffer->_d()->metadata();
			fmd.status = FrameMetadata::FrameSuccess;
			fmd.sequence = sequence_;
			fmd.timestamp = t;
			for (auto &p : fmd.planes())
				p.bytesused = cfg.frameSize;
			if (cfg.pixelFormat != formats::YUV420)
				continue;
			MappedFrameBuffer mapped(buffer, MappedFrameBuffer::MapFlag::Write);
			Span<uint8_t> to = mapped.planes()[0];
			std::ifstream f(at(number_ + ".y"), std::ios::binary | std::ios::ate);
			std::vector<char> seen(f ? static_cast<size_t>(f.tellg()) : 0);
			f.seekg(0).read(seen.data(), seen.size());
			memset(to.data(), 128, to.size());
			for (unsigned int y = 0; y < cfg.size.height; y++) {
				uint8_t *line = to.data() + y * cfg.stride;
				memset(line, 0, cfg.stride); /* what is right of the picture is no picture */
				if (seen.size() == cfg.size.width * cfg.size.height)
					memcpy(line, &seen[y * cfg.size.width], cfg.size.width);
				else
					memset(line, 100, cfg.size.width);
			}
		}
		sequence_++;
	}

	const bool focuses_;
	std::unique_ptr<Sync> sync_;
	std::mutex mutex_;
	std::condition_variable wake_;
	bool stopped_ = false, failed_ = false, autoTime_ = true, autoGain_ = true;
	int64_t shortest_, longest_;
	unsigned int sequence_ = 0;
	std::deque<Exposure> coming_;
	Exposure set_{ 20000, 1.0f };
	float lens_ = 1.0f;
};

/* ------------------------------------------------------- what may be asked of it */
class PretendConfiguration : public CameraConfiguration
{
public:
	PretendConfiguration(PretendCamera *data)
		: data_(data), mode_(data->modes_.back()) {}

	Status validate() override
	{
		if (config_.empty() || config_.size() > 3)
			return Invalid;
		Status status = validateColorSpaces(ColorSpaceFlag::StreamsShareColorSpace);

		Size want = config_[0].size;
		for (const StreamConfiguration &cfg : config_)
			if (raw(cfg.pixelFormat))
				want = cfg.size;
		if (sensorConfig)
			want = sensorConfig->outputSize;
		auto off = [&](const Mode &m) { return abs(int(m.size.width) - int(want.width)) + abs(int(m.size.height) - int(want.height)); };
		mode_ = *std::min_element(data_->modes_.begin(), data_->modes_.end(), [&](const Mode &a, const Mode &b) { return off(a) < off(b); });
		if (sensorConfig && (off(mode_) || sensorConfig->bitDepth != 10)) {
			LOG(Pretend, Error) << "Invalid sensor configuration: bitDepth/size mismatch";
			return Invalid;
		}

		for (StreamConfiguration &cfg : config_) {
			const PixelFormat was = cfg.pixelFormat;
			const Size size = cfg.size;
			if (raw(cfg.pixelFormat)) {
				cfg.pixelFormat = formats::SRGGB10_CSI2P;
				cfg.size = mode_.size;
			} else {
				cfg.size.boundTo(data_->modes_.back().size);
				cfg.size.alignDownTo(2, 2);
			}
			if (cfg.pixelFormat != was || cfg.size != size)
				status = Adjusted;
			const PixelFormatInfo &info = PixelFormatInfo::info(cfg.pixelFormat);
			cfg.stride = info.stride(cfg.size.width, 0, info.numPlanes() > 1 ? 128 : 64); /* a Pi 5's: wider than the picture */
			if (info.numPlanes() == 3)
				cfg.frameSize = info.frameSize(cfg.size, { cfg.stride, cfg.stride / 2, cfg.stride / 2 });
			else
				cfg.frameSize = info.frameSize(cfg.size, { cfg.stride, cfg.stride, 0 });
		}
		return status;
	}

	static bool raw(const PixelFormat &f)
	{
		return PixelFormatInfo::info(f).colourEncoding == PixelFormatInfo::ColourEncodingRAW;
	}

	PretendCamera *data_;
	Mode mode_;
};

class PipelineHandlerPretend : public PipelineHandler
{
public:
	PipelineHandlerPretend(CameraManager *manager)
		: PipelineHandler(manager) {}

	~PipelineHandlerPretend()
	{
		if (mine_)
			here_ = false;
	}

	std::unique_ptr<CameraConfiguration> generateConfiguration(Camera *camera, Span<const StreamRole> roles) override
	{
		PretendCamera *d = data(camera);
		auto config = std::make_unique<PretendConfiguration>(d);
		const Size largest = d->modes_.back().size;
		for (const StreamRole role : roles) {
			std::map<PixelFormat, std::vector<SizeRange>> has;
			if (role == StreamRole::Raw) {
				for (const Mode &m : d->modes_)
					has[formats::SRGGB10_CSI2P].push_back(SizeRange(m.size));
			} else {
				for (const PixelFormat &f : { formats::YUV420, formats::XRGB8888, formats::XBGR8888, formats::RGB888, formats::BGR888 })
					has[f] = { SizeRange({ 32, 32 }, largest, 2, 2) };
			}
			StreamFormats all(has);
			StreamConfiguration cfg(all);
			cfg.size = role == StreamRole::Viewfinder ? Size(800, 600) : largest;
			cfg.pixelFormat = role == StreamRole::Raw ? formats::SRGGB10_CSI2P : role == StreamRole::Viewfinder ? formats::XRGB8888 : formats::YUV420;
			cfg.colorSpace = role == StreamRole::Raw ? ColorSpace::Raw : ColorSpace::Sycc;
			cfg.bufferCount = 4;
			config->addConfiguration(cfg);
		}
		return config;
	}

	int configure(Camera *camera, CameraConfiguration *config) override
	{
		PretendCamera *d = data(camera);
		d->setMode(static_cast<PretendConfiguration *>(config)->mode_);
		for (unsigned int i = 0; i < config->size(); i++)
			config->at(i).setStream(&d->streams_[i]);
		return 0;
	}

	int exportFrameBuffers(Camera *, Stream *, std::vector<std::unique_ptr<FrameBuffer>> *) override
	{
		return -ENOBUFS; /* Picamera2 brings its own */
	}

	/* One program at a time, which on a Pi is seen to by locks on its media devices. */
	bool acquireDevice(Camera *camera) override
	{
		PretendCamera *d = data(camera);
		d->lock_ = open(at("lock" + d->number_).c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
		if (!flock(d->lock_, LOCK_EX | LOCK_NB))
			return true;
		close(d->lock_);
		return false;
	}

	void releaseDevice(Camera *camera) override
	{
		close(data(camera)->lock_);
	}

	int start(Camera *camera, const ControlList *controls) override
	{
		PretendCamera *d = data(camera);
		if (there("stuck" + d->number_)) /* its registers are written down the same cable */
			return -EREMOTEIO;
		d->done.connect(this, &PipelineHandlerPretend::done);
		d->lost.connect(this, &PipelineHandlerPretend::lost);
		d->begin(controls);
		return 0;
	}

	void stopDevice(Camera *camera) override
	{
		PretendCamera *d = data(camera);
		d->end();
		thread()->dispatchMessages(Message::Type::InvokeMessage, this); /* those that were on their way */
		d->done.disconnect(this);
		d->lost.disconnect(this);
		for (Request *r : d->queued_)
			cancelRequest(r);
		d->queued_.clear();
	}

	int queueRequestDevice(Camera *camera, Request *request) override
	{
		return data(camera)->push(request) ? 0 : -EINVAL;
	}

	bool match(DeviceEnumerator *) override
	{
		if (here_)
			return false;
		here_ = mine_ = true;
		const std::string model = told<std::string>("model", "imx219"), i2c = model == "imx708" ? "@1a" : "@10";
		for (unsigned int k : { 1, 0 }) {
			if (there("gone" + std::to_string(k)))
				continue;
			auto d = std::make_unique<PretendCamera>(this, k, model);
			std::set<Stream *> streams;
			for (Stream &s : d->streams_)
				streams.insert(&s);
			registerCamera(Camera::create(std::move(d), std::string("/base/axi/pcie@120000/rp1/i2c@8") + (k ? "0" : "8") + "000/" + model + i2c, streams));
		}
		return true;
	}

private:
	static bool here_;
	bool mine_ = false;

	PretendCamera *data(Camera *camera)
	{
		return static_cast<PretendCamera *>(camera->_d());
	}

	void done(Request *request)
	{
		for (auto const &[stream, buffer] : request->buffers())
			completeBuffer(request, buffer);
		completeRequest(request);
	}

	void lost(Request *request)
	{
		cancelRequest(request);
	}
};

bool PipelineHandlerPretend::here_ = false;

REGISTER_PIPELINE_HANDLER(PipelineHandlerPretend, "virtual")

} /* namespace libcamera */
