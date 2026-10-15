import { expect, test } from '@playwright/test'

// Chromium's fake camera (a moving test pattern, no hands) streamed through the real /api/live socket and MediaPipe.
test.use({
  permissions: ['camera'],
  launchOptions: {
    ...(process.env.PLAYWRIGHT_CHROMIUM_PATH ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH } : {}),
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'],
  },
})

test('live translation streams the camera and reports hand tracking', async ({ page }) => {
  const tracking: number[] = []
  page.on('websocket', (ws) => {
    if (!ws.url().endsWith('/api/live')) return
    ws.on('framereceived', (f) => {
      const m = JSON.parse(String(f.payload))
      if (m.type === 'tracking') tracking.push(m.hands)
    })
  })
  await page.goto('/#/live')
  await page.getByRole('button', { name: 'Start live translation' }).click()
  await expect(page.getByText('No hands in view')).toBeVisible({ timeout: 30_000 })
  await expect.poll(() => tracking.length, { timeout: 15_000 }).toBeGreaterThan(5)
  expect(tracking.every((n) => n === 0)).toBe(true)
  await expect(page.getByRole('dialog', { name: 'Live translation call' })).toBeVisible()
  await page.getByRole('button', { name: 'End call' }).click()
  await expect(page.getByRole('button', { name: 'Start live translation' })).toBeVisible()
})
