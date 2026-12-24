import { defineConfig } from 'vite';

export default defineConfig({
  // Lets `tailscale serve` pass requests on under the machine's tailnet name.
  preview: { host: '127.0.0.1', allowedHosts: ['.ts.net'] },
});
