// Liveness/readiness probe for the web server itself. Deliberately does not call the backend: a backend outage
// should show the app's own error screens, not take the web pods down too.
export const dynamic = "force-dynamic";

export function GET() {
  return Response.json({ status: "ok" });
}
