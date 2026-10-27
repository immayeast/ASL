import { expect, test } from '@playwright/test'

// Chromium's fake camera (no hands) through the real /api/conversation socket, MediaPipe and the offline (rule) agent.
test.use({
  permissions: ['camera'],
  launchOptions: {
    ...(process.env.PLAYWRIGHT_CHROMIUM_PATH ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH } : {}),
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'],
  },
})

test('conversation: the agent greets, answers a typed message, and replies in ASL', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Start conversation' }).click()
  const call = page.getByRole('dialog', { name: 'Conversation call' })
  await expect(call.getByText(/Hi! I'm the ASL Conversation Agent/)).toBeVisible({ timeout: 30_000 })
  await expect(call.getByText('No hands in view')).toBeVisible({ timeout: 30_000 })

  await call.getByRole('button', { name: 'Type instead' }).click()
  await call.getByLabel('Type a message').fill('thank you')
  await call.getByRole('button', { name: 'Send' }).click()
  await expect(call.getByText("You're welcome! Happy to help.")).toBeVisible({ timeout: 15_000 })
  if (process.env.E2E_SCREENSHOTS) await page.screenshot({ path: `${process.env.E2E_SCREENSHOTS}/conversation-words.png` })

  await call.getByRole('radio', { name: 'ASL' }).click()
  await call.getByLabel('Type a message').fill('what is your name')
  await call.getByRole('button', { name: 'Send' }).click()
  const tile = call.getByRole('region', { name: 'ASL Conversation Agent' })
  await expect(tile.getByRole('list', { name: 'Reply in ASL' })).toContainText('NAME', { timeout: 15_000 })
  await expect(tile.getByText(/fingerspelling/)).toBeVisible({ timeout: 10_000 })
  if (process.env.E2E_SCREENSHOTS) {
    await page.screenshot({ path: `${process.env.E2E_SCREENSHOTS}/conversation-asl.png` })
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: `${process.env.E2E_SCREENSHOTS}/conversation-phone.png` })
  }

  await call.getByRole('button', { name: 'End call' }).click()
  await expect(page.getByRole('heading', { name: 'Last conversation' })).toBeVisible()
})
