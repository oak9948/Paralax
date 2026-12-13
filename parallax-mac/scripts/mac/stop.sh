#!/bin/bash
# Stop the app and the local FRC Judge reader.
cd "$(dirname "$0")/../.."
web/stop.sh
web/stop_judge.sh
