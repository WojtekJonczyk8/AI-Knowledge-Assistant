import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `npm run dev` serves the page on :5173 and forwards /api/* to the FastAPI server, so the browser
// only ever talks to one origin (no CORS setup needed). Start the API first:
//   .venv/bin/uvicorn main:build_app --factory --app-dir stage7 --port 8000
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/test/setup.ts",
  },
});
