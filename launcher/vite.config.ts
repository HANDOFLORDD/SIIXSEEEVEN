import { defineConfig } from "vite";

// The window loads the built files over Tauri's own protocol, so every URL is
// relative. The dev server's port matches `tauri.conf.json`.
export default defineConfig({
  base: "./",
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "chrome110",
    sourcemap: false,
  },
});
