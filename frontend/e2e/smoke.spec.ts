import { expect, test } from '@playwright/test'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const clip = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'hands.mp4')

async function interpret(page: import('@playwright/test').Page, scenario: string) {
  await page.goto('/#/interpret')
  await page.getByLabel(/image or short video/i).setInputFiles(clip)
  await expect(page.getByLabel('Selected video preview')).toBeVisible()
  await page.getByLabel('Demo scenario').selectOption(scenario)
  await page.getByRole('button', { name: 'Interpret' }).click()
}

test('clear demo sign is accepted, labelled as demo, and traced', async ({ page }) => {
  await interpret(page, 'clear_sign')
  await expect(page.getByText('“Hello”')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/demo/i).first()).toBeVisible()
  const trace = page.getByRole('list', { name: 'Agent execution trace' })
  await expect(trace.getByText(/^hands visible in/)).toBeVisible()
  await expect(trace.getByText('Decided: finalize_interpretation')).toBeVisible()
})

test('ambiguous demo sign asks the signer, and the answer is used', async ({ page }) => {
  await interpret(page, 'ambiguous')
  await expect(page.getByText('Needs your confirmation')).toBeVisible({ timeout: 30_000 })
  await page.getByRole('button', { name: /Thank you/ }).click()
  await expect(page.getByText('“Thank you”')).toBeVisible({ timeout: 15_000 })
  await expect(page.getByText('Confirmed by signer')).toBeVisible()
})

test('unsupported demo sign abstains and the other pages load', async ({ page }) => {
  await interpret(page, 'unsupported_sign')
  await expect(page.getByText('No interpretation').first()).toBeVisible({ timeout: 30_000 })
  for (const name of ['History', 'Evaluation', 'About']) {
    await page.getByRole('link', { name, exact: false }).first().click()
    await expect(page.getByRole('heading').first()).toBeVisible()
  }
})
