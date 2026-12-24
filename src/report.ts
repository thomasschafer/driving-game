/** Send a line to the machine serving the game, when it asks for that (`npm run serve`). */
export function report(message: string): void {
  if (!import.meta.env.VITE_CLIENT_LOG) return;
  void fetch(`${import.meta.env.BASE_URL}client-log`, { method: 'POST', body: message, keepalive: true }).catch((error: unknown) => {
    console.warn('Could not send a report:', error);
  });
}

/** A readable description of anything that might be thrown. */
export function describe(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  if (error instanceof Event) return `${error.type} event`;
  return String(error);
}
