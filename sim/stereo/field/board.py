"""The chessboard for the bench, as a page to print.

    python3 -m stereo.field board board.pdf            # A3; --paper A2 is better still

Bigger is better: the lens is sharp far away, so the further off the board can
be and still fill the picture, the better its corners are read.  Black squares
on a sheet with a square's width of white all round, which is what the
detector looks for, and a line to hold a rule against, because printers
shrink.

It need not be quite flat, or printed quite to size, or stay just as it is:
bench.py finds the board's own shape, and how it gave in each view.  Bent like a
parabola, that is, so stick it to card or board; loose paper does as it likes.
"""
BOARD = (9, 6)                       # inner corners, across and down: one odd and one even, so that it has a right way up
A0 = (841, 1189)                     # mm (ISO 216); each size after it is the one before folded across


def paper(name):
    """mm, (across, down) of an ISO sheet lying on its side."""
    if len(name) != 2 or name[0].upper() != "A" or not name[1].isdigit():
        raise ValueError("%s is not a paper size; A3 is" % name)
    short, long = A0
    for _ in range(int(name[1])):
        short, long = long // 2, short
    return long, short


def drawing(name="A3", board=BOARD):
    """(sheet (across, down), square, [black rectangles (x, y, across, down)]),
    mm from the sheet's top left corner."""
    W, H = paper(name)
    across, down = board[0] + 1, board[1] + 1
    a = int(min(W / (across + 2), H / (down + 2)))
    x, y = (W - across * a) / 2, (H - down * a) / 2
    return (W, H), a, [(x + j * a, y + i * a, a, a) for i in range(down) for j in range(across) if (i + j) % 2]


def pdf(name="A3", board=BOARD):
    """The page, bytes: small enough to write by hand, and nothing to install."""
    (W, H), a, black = drawing(name, board)
    rule = 100 * int((W - 2 * a) / 100)
    left, low = (W - rule) / 2, a / 4
    draw = ["%g 0 0 %g 0 0 cm" % (72 / 25.4, 72 / 25.4), "0 g"]                          # from here on in mm, up from the bottom left
    draw += ["%g %g %g %g re f" % (x, H - y - h, w, h) for x, y, w, h in black]
    draw += ["0.4 g 0.4 G 0.25 w"] + ["%g %g m %g %g l S" % q for q in ((left, low, left + rule, low), (left, low - 2, left, low + 2),
                                                                      (left + rule, low - 2, left + rule, low + 2))]
    draw += ["BT /F 3.6 Tf %g %g Td (%s) Tj ET" % (left, low + 3, "%d x %d squares of %d mm.  Print at 100%%, not fitted to the page: this line is "
                                                  "%d mm.  Stick it to board or thick card." % (board[0] + 1, board[1] + 1, a, rule))]
    stream = "\n".join(draw)
    parts = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
             "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] /Contents 4 0 R /Resources << /Font << /F 5 0 R >> >> >>"
             % (W * 72 / 25.4, H * 72 / 25.4), "<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
             "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, at = "%PDF-1.4\n", []
    for k, p in enumerate(parts):
        at.append(len(out))
        out += "%d 0 obj\n%s\nendobj\n" % (k + 1, p)
    return (out + "xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1) + "".join("%010d 00000 n \n" % q for q in at)
            + "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(at) + 1, len(out))).encode("ascii")
