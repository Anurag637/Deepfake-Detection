import { BACKEND_DEFAULTS, SANDBOX_PLANS } from "../../lib/constants";
import { Link } from "../../lib/router";

export function PricingPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-8 px-6 py-12">
      <header className="space-y-3">
        <h1 className="vl-page-title">Sandbox plans and limits</h1>
        <p className="vl-marketing-body">
          VeriLens AI is open source ({BACKEND_DEFAULTS.licenseName} license). These tiers are sandbox plans for testing real monthly quota enforcement and API keys. No payment forms or credit cards are used.
        </p>
      </header>

      <div className="vl-panel overflow-hidden">
        <div className="vl-table-wrap">
          <table className="vl-table">
            <caption className="visually-hidden">Comparison of VeriLens AI sandbox plans</caption>
            <thead>
              <tr>
                <th scope="col">Plan</th>
                <th scope="col">Price</th>
                <th scope="col">Monthly scan quota</th>
                <th scope="col">Batch limit</th>
                <th scope="col">API access</th>
                <th scope="col">Exports</th>
              </tr>
            </thead>
            <tbody>
              {SANDBOX_PLANS.map((plan) => (
                <tr key={plan.id}>
                  <th scope="row" className="font-semibold">
                    {plan.name}
                    <span className="block text-[12px] font-normal vl-muted">{plan.billingNote}</span>
                  </th>
                  <td data-label="Price">Sandbox ($0)</td>
                  <td data-label="Monthly scan quota" className="vl-tabular">
                    {plan.monthlyQuota.toLocaleString()} scans / month
                  </td>
                  <td data-label="Batch limit">{plan.batchLimit}</td>
                  <td data-label="API access">{plan.apiAccess}</td>
                  <td data-label="Exports">{plan.exports}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <section className="space-y-3 text-[15px] vl-muted">
        <h2 className="vl-section-title">Rate limits and upload caps</h2>
        <p>
          Defaults enforced by the backend: {BACKEND_DEFAULTS.rateLimitAnalyzePerMin} analysis requests per minute per IP, {BACKEND_DEFAULTS.rateLimitAuthPerMin} auth requests per minute per IP, {BACKEND_DEFAULTS.maxImageMb} MB max image, {BACKEND_DEFAULTS.maxVideoMb} MB max video, and {BACKEND_DEFAULTS.maxAudioMb} MB max audio.
        </p>
      </section>

      <div className="flex flex-wrap gap-3">
        <Link to="/signup" className="vl-btn vl-btn-primary">Create free account</Link>
        <Link to="/app/usage" className="vl-btn vl-btn-secondary">Open plan switcher</Link>
      </div>
    </div>
  );
}
