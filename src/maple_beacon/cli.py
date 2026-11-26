"""Pre-generate insights for the largest recipients.

Run from cron or a scheduled pipeline, for example after each quarterly
dataset refresh. Batch runs have their own cap and do not use up the
visitors' daily allowance.
"""

from __future__ import annotations

import argparse
import logging

from maple_beacon.app import build_beacon
from maple_beacon.config import Settings

LOGGER = logging.getLogger("maple_beacon.pregenerate")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=100, help="recipients to consider")
    parser.add_argument(
        "--max-new",
        type=int,
        default=25,
        help="maximum new generations in this run (cost cap)",
    )
    parser.add_argument(
        "--include-people",
        action="store_true",
        help="also pre-generate for individuals (off by default)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    beacon = build_beacon(Settings.from_environment())
    if beacon.generator is None:
        LOGGER.error("OPENAI_API_KEY is not set; nothing to do.")
        return 1

    generated = 0
    for item in beacon.top_recipients(limit=args.top, include_people=args.include_people):
        if generated >= args.max_new:
            break
        recipient_id = item["recipientId"]
        if item.get("isAggregate"):
            continue
        outcome, token = beacon.request(
            recipient_id, origin="batch", client_hash=None, limit=args.max_new
        )
        if outcome != "started" or token is None:
            LOGGER.info("%s: %s (%s)", item["name"], outcome, recipient_id)
            if outcome == "global_limit":
                break
            continue
        profile = beacon.profile(recipient_id)
        if profile is None:
            beacon.store.fail(recipient_id, "recipient not found", token=token)
            continue
        LOGGER.info("Generating %s (%s)", item["name"], recipient_id)
        beacon.run(recipient_id, profile, token)
        generated += 1
    LOGGER.info("Generated %s new insights", generated)
    beacon.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
