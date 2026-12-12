import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': resolve(rootDir, 'src'),
    },
  },
  // Demo link (scripts/demo-link.ps1, Phase 22): `vite preview` serves a
  // production build made with VITE_API_BASE_URL=/api/v1 and forwards /api to the
  // backend on this machine, so one public address (a Cloudflare quick tunnel to
  // this port) serves the whole app and the backend itself is never exposed.
  // Local development (npm run dev, API at localhost:8000) is unchanged.
  preview: {
    host: '127.0.0.1',
    port: 4173,
    strictPort: true,
    allowedHosts: ['.trycloudflare.com'],
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
});