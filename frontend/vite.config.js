import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // BUG-23 fix: proxy API calls to the backend so the frontend works
    // regardless of which port Vite picks, and removes CORS coupling.
    proxy: {
      '/chat': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/reindex': 'http://localhost:8000',
    },
  },
})
