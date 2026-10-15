import { defineConfig } from '@playwright/test'

// Browser smoke test: real FastAPI backend in demo mode + Vite dev server.
// Uses PLAYWRIGHT_CHROMIUM_PATH (or the system Playwright browser) and a throwaway data dir.
const python = process.env.ASL_PYTHON ?? '../backend/.venv/bin/python'
const dataDir = process.env.ASL_E2E_DATA_DIR ?? `/tmp/asl-bridge-e2e-${Date.now()}`

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  use: {
    baseURL: 'http://127.0.0.1:5173',
    launchOptions: process.env.PLAYWRIGHT_CHROMIUM_PATH ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH } : {},
  },
  webServer: [
    {
      command: `${python} -m uvicorn app.main:app --host 127.0.0.1 --port 8000`,
      cwd: '../backend',
      url: 'http://127.0.0.1:8000/api/health',
      env: { ASL_DEMO_MODE: 'true', ASL_LLM_PROVIDER: 'rule', ASL_DATA_DIR: dataDir },
      reuseExistingServer: false,
      timeout: 60_000,
    },
    { command: 'npx vite --host 127.0.0.1 --port 5173 --strictPort', url: 'http://127.0.0.1:5173', reuseExistingServer: false, timeout: 60_000 },
  ],
})
