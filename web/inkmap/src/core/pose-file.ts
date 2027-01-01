// How a built page keeps one pose: each body point once (217 KB), where the catalog's library repeats it for every
// triangle corner (1.3 MB). `vertexOfCorner` is the body's own list, so the corners come back bit for bit.

/** The file is named by the digest of the pose's corners: an unchanged pose is the same file in the next version. */
export const poseFile = (chunkSha256: string): string => `bodies/poses/${chunkSha256}.bin`;

export function posePoints(corners: ArrayBuffer, vertexOfCorner: ArrayLike<number>, vertexCount: number): ArrayBuffer {
  const from = new Uint32Array(corners);
  const points = new Uint32Array(vertexCount * 3);
  for (let corner = 0; corner < vertexOfCorner.length; corner += 1) {
    const vertex = vertexOfCorner[corner];
    for (let axis = 0; axis < 3; axis += 1) points[vertex * 3 + axis] = from[corner * 3 + axis];
  }
  return points.buffer;
}

export function poseCorners(points: ArrayBuffer, vertexOfCorner: ArrayLike<number>): ArrayBuffer {
  const from = new Uint32Array(points);
  const corners = new Uint32Array(vertexOfCorner.length * 3);
  for (let corner = 0; corner < vertexOfCorner.length; corner += 1) {
    const vertex = vertexOfCorner[corner];
    for (let axis = 0; axis < 3; axis += 1) corners[corner * 3 + axis] = from[vertex * 3 + axis];
  }
  return corners.buffer;
}
