"""Show the synthetic clinic the seed produces and check it against the active risk model.

    python data/seed.py

Nothing is written to disk yet: the app seeds itself in memory at start-up.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from hadir import seeding  # noqa: E402
from hadir.config import ClinicConfig  # noqa: E402
from hadir.core import build_core  # noqa: E402
from hadir.shared.clock import CLINIC_TZ, AppClock, SystemClock  # noqa: E402

EXPECTED_AT_RISK = range(12, 16)


def main() -> None:
    config = ClinicConfig()
    clinic_date = seeding.next_clinic_day(SystemClock().now().date(), config)
    # The app's clock starts the afternoon before the clinic day, outside quiet hours.
    start = datetime.combine(clinic_date - timedelta(days=1), time(14, 0), tzinfo=CLINIC_TZ)
    core = build_core(clock=AppClock(start), config=config)
    data = seeding.generate(clinic_date, booked_at=start, config=config)
    seeding.load(core, data)
    plan = core.prepare_run(clinic_date, "seed-check")
    at_risk = len(plan.at_risk) + len(plan.reserved_for_demo)

    print(f"Clinic day:        {clinic_date:%A %d %B %Y}")
    print(f"Scored by:         {core.risk.scorer_name}")
    print(f"Patients:          {len(data.patients)} (synthetic, with canary values)")
    print(f"Appointments:      {len(data.appointments)}")
    for slot_type, count in sorted(Counter(a.type.value for a in data.appointments).items()):
        print(f"  {slot_type:<18}{count}")
    print(f"Open slots ahead:  {sum(1 for s in data.slots if s.start.date() != clinic_date)}")
    print(f"Waitlist:          {len(data.waitlist)}")
    print(f"At risk:           {at_risk} at threshold {config.risk_threshold}")
    print(f"  to contact:      {len(plan.to_contact)}")
    print(f"  reserved (demo): {len(plan.reserved_for_demo)}")

    if "placeholder" in core.risk.scorer_name:
        print("\nNote: the risk model is the placeholder. Run `make train` with the public dataset.")
    if at_risk not in EXPECTED_AT_RISK:
        print(
            f"\nNote: {at_risk} at-risk appointments is outside the intended "
            f"{EXPECTED_AT_RISK.start} to {EXPECTED_AT_RISK.stop - 1}. Adjust risk_threshold in "
            "hadir/config.py for this model."
        )


if __name__ == "__main__":
    main()
