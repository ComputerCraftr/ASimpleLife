# Binary DAG snapshot version 1

This native format stores one complete B3/S23 universe as a shared quadtree. It does not expand the universe into individual live cells. The world origin and generation are preserved; legacy text snapshots remain readable.

All integers are little-endian. The file begins with ASCII `# hashlife-binary v1` and a newline, then the six ASCII bytes `B3/S23` followed by a zero byte, a `u64` generation and two signed `i64` coordinates for the root origin. Records follow in postorder; each node record receives the next zero-based index. The final record identifies the root, and no bytes may follow it.

- Tag `1`: one byte whose low four bits describe the NW, NE, SW and SE cells of a 2×2 square. The high four bits must be zero.
- Tag `2`: one byte for the node level (at least 2), then four references in NW, NE, SW and SE order. Every child must have the preceding level.
- Tag `4`: one byte for the level (at least 2) and one state byte, 0 for an entirely dead square and 1 for an entirely live square. Writers emit this only when exact population authenticates uniformity.
- Tag `3`: a single root reference, ending the file.

A reference is a `u32` followed by one frame byte. Codes 0 and 1 are dead and live cells, respectively; code `2+n` refers to previously defined node `n`. Frames 0–7 are identity, rotations by 90/180/270 degrees, reflection across the vertical axis, and that reflection followed by those three rotations. The frame maps the occurrence to the stored record. To resolve frame 1, place a stored cell `(x,y)` at `(y,max-x)` within the square. Coordinates use x to the right and y downward.

The writer visits reachable arena nodes in their physical frames and records each shared node once. New files use identity frame references. Readers also accept the rotated and reflected references emitted by older versions of the writer.

Readers reject invalid frames, non-earlier or missing references, inconsistent levels, malformed or truncated records, unsupported rule/version, invalid root geometry, and trailing data. Import remains subject to the engine memory limit. Successful parsing and reconstruction are required before publishing the new root; failures preserve the previously published universe.
