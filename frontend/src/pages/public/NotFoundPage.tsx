import { Link } from "../../lib/router";

export function NotFoundPage() {
  return (
    <div className="mx-auto max-w-lg px-6 py-20 text-center space-y-4">
      <p className="vl-tabular text-[14px] font-medium vl-muted">404</p>
      <h1 className="vl-page-title">Page not found</h1>
      <p className="text-[15px] vl-muted">
        The address you requested does not match a page in VeriLens AI.
      </p>
      <div className="flex flex-wrap justify-center gap-2 pt-2">
        <Link to="/" className="vl-btn vl-btn-primary">Go home</Link>
        <Link to="/app" className="vl-btn vl-btn-secondary">Open dashboard</Link>
      </div>
    </div>
  );
}
