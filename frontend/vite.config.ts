import { defineConfig } from "vite";

// In dev, forward /api calls to the FastAPI server.
export default defineConfig({
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
