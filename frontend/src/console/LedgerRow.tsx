import type { Ledger } from "../api";
import { Icon } from "../Icon";
import { money } from "../words";

// The day's totals. Each figure stands next to the words that say what it counts.
export function LedgerRow({ ledger, started }: { ledger: Ledger; started: boolean }) {
  if (!started) {
    return (
      <section className="ledger ledger--waiting" aria-label="Totals">
        <Icon name="info" />
        <p>
          Nobody has been contacted yet. Start the outreach to score the day and contact the
          patients most likely to miss their appointment.
        </p>
      </section>
    );
  }
  const parts = [
    ledger.confirmed && `${ledger.confirmed} confirmed`,
    ledger.rescheduled && `${ledger.rescheduled} rebooked`,
    ledger.converted_to_video && `${ledger.converted_to_video} by video`,
  ].filter(Boolean);

  return (
    <section className="ledger" aria-label="Totals">
      <div className="ledger__items">
        <p className="ledger__item">
          <b className="figure figure--risk">{ledger.at_risk}</b>
          <span className="ledger__label">
            {ledger.at_risk === 1 ? "appointment at risk" : "appointments at risk"}
          </span>
          <span className="ledger__detail">worth {money(ledger.at_risk_value_aed)}</span>
        </p>
        <p className="ledger__item">
          <b className="figure figure--good">{ledger.resolved}</b>
          <span className="ledger__label">resolved by the agent</span>
          {parts.length > 0 && <span className="ledger__detail">{parts.join(", ")}</span>}
        </p>
        <p className="ledger__item">
          <b className="figure figure--wait">{ledger.slots_refilled}</b>
          <span className="ledger__label">
            of {ledger.slots_freed} freed {ledger.slots_freed === 1 ? "slot" : "slots"} refilled
          </span>
          {ledger.refilled_value_aed > 0 && (
            <span className="ledger__detail">worth {money(ledger.refilled_value_aed)}</span>
          )}
        </p>
        {ledger.protected_aed_simulated !== null && (
          <p className="ledger__item ledger__item--wide">
            <b className="figure figure--good">{money(ledger.protected_aed_simulated)}</b>
            <span className="ledger__label">protected</span>
            <span className="ledger__detail">
              attended value against a day with no outreach, simulated attendance
            </span>
          </p>
        )}
        <p className="ledger__item">
          <b className="figure">{ledger.minutes_saved}</b>
          <span className="ledger__label">
            coordinator {ledger.minutes_saved === 1 ? "minute" : "minutes"} saved
          </span>
        </p>
        <p className="ledger__item">
          <b className={`figure ${ledger.open_escalations ? "figure--alarm" : ""}`}>
            {ledger.open_escalations}
          </b>
          <span className="ledger__label">waiting for a person</span>
          {ledger.urgent_open_escalations > 0 && (
            <span className="ledger__detail ledger__detail--urgent">
              <Icon name="urgent" />
              {ledger.urgent_open_escalations} urgent
            </span>
          )}
        </p>
      </div>
      <p className="ledger__note">Simulated run. Values in AED are illustrative.</p>
    </section>
  );
}
