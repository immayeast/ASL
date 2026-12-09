import { describe, expect, it } from 'vitest'
import { cropRect, followView, FULL_VIEW, inFrame, type View } from '../hooks/useLiveTranslation'

/** A MediaPipe body (fractions of the frame) with the nose and shoulders where given. */
function body(nose: [number, number], left: [number, number], right: [number, number]) {
  const p: number[][] = Array.from({ length: 25 }, () => [0.5, 0.5])
  p[0] = nose
  p[11] = left
  p[12] = right
  return p
}

describe('cropRect', () => {
  it('cuts a centred tall strip out of a wide webcam frame', () => {
    const r = cropRect(1280, 720, 1.7)
    expect(r.w * 1280).toBeCloseTo(720 / 1.7)
    expect(r.x).toBeCloseTo((1 - r.w) / 2)
    expect([r.y, r.h]).toEqual([0, 1])
  })
  it('keeps the whole frame without a crop, or when the frame is already tall enough', () => {
    expect(cropRect(1280, 720)).toEqual(FULL_VIEW)
    expect(cropRect(720, 1280, 1.7)).toEqual(FULL_VIEW)
  })
})

describe('followView', () => {
  const [vw, vh] = [1280, 720]
  // signer off to the left and a little far: shoulders 100 px apart around x = 300 px
  const pose = body([300 / vw, 200 / vh], [350 / vw, 270 / vh], [250 / vw, 270 / vh])

  it('snaps from the whole frame to a tall box around the signer', () => {
    const v = followView(FULL_VIEW, pose, vw, vh, 1.7)
    expect((v.h * vh) / (v.w * vw)).toBeCloseTo(1.7)
    expect(v.x + v.w / 2).toBeCloseTo(300 / vw) // centred on the shoulders
    expect(v.y * vh).toBeLessThan(200) // head room above the nose
    expect(v.h * vh).toBeCloseTo(3.2 * 100 * 1.7) // about three shoulder widths across
  })

  it('glides toward the signer instead of jumping, and sits still once there', () => {
    const start = cropRect(vw, vh, 1.7)
    const step = followView(start, pose, vw, vh, 1.7)
    const target = followView(FULL_VIEW, pose, vw, vh, 1.7)
    expect(step.x).toBeLessThan(start.x)
    expect(step.x).toBeGreaterThan(target.x)
    let v: View = start
    for (let i = 0; i < 60; i++) v = followView(v, pose, vw, vh, 1.7)
    expect(v.x).toBeCloseTo(target.x, 1)
    expect(followView(v, pose, vw, vh, 1.7)).toBe(v)
  })

  it('stays inside the frame and does not zoom in too far', () => {
    const near = body([0.98, 0.1], [0.99, 0.2], [0.97, 0.2]) // tiny, at the right edge and top
    const v = followView(FULL_VIEW, near, vw, vh, 1.7)
    expect(v.x + v.w).toBeLessThanOrEqual(1 + 1e-9)
    expect(v.y).toBeGreaterThanOrEqual(0)
    expect(v.h).toBeCloseTo(0.4)
    const big = body([0.5, 0.2], [0.8, 0.6], [0.2, 0.6]) // very close to the camera
    expect(followView(FULL_VIEW, big, vw, vh, 1.7)).toMatchObject({ y: 0, h: 1 })
  })

  it('maps points in the box back to the whole frame', () => {
    expect(inFrame({ x: 0.25, y: 0.1, w: 0.5, h: 0.8 }, [0.5, 0.5])).toEqual([0.5, 0.5])
  })
})
