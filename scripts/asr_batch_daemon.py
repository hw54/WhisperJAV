#!/usr/bin/env python3
"""Cross-platform Dual-ASR batch daemon wrapper (`whisperjav-asr-batch`)."""
from whisperjav.batch.asr_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
