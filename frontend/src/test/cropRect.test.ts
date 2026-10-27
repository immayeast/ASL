import { describe, expect, it } from 'vitest'
import { cropRect } from '../hooks/useLiveTranslation'

describe('cropRect', () => {
  it('cuts a centred tall strip out of a wide webcam frame', () => {
    const r = cropRect(1280, 720, 1.7)
    expect(r.w * 1280).toBeCloseTo(720 / 1.7)
    expect(r.x).toBeCloseTo((1 - r.w) / 2)
  })
  it('keeps the whole frame without a crop, or when the frame is already tall enough', () => {
    expect(cropRect(1280, 720)).toEqual({ x: 0, w: 1 })
    expect(cropRect(720, 1280, 1.7)).toEqual({ x: 0, w: 1 })
  })
})
