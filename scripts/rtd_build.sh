#!/usr/bin/env bash
# Read the Docs build helper: run sphinx-build in the background and report
# its progress in several short RTD commands.
#
# RTD stores the output of a build command only when the command ends; a
# command that RTD kills at its time limit leaves no log at all.  Running the
# build in the background and printing its log (plus a process snapshot) in
# several short commands keeps a log of everything up to a hang.
#
#   rtd_build.sh start <sphinx-build arguments...>   start the build
#   rtd_build.sh monitor <seconds>                   wait up to <seconds>, print new log lines + processes
#   rtd_build.sh finish <seconds>                    wait up to <seconds>, print the rest, exit with sphinx's code

set -u
DIR="${RTD_BUILD_DIR:-/tmp/rtd_build}"
LOG="$DIR/sphinx.log"
CODE="$DIR/exit_code"
OFFSET="$DIR/offset"

print_new_lines() {
    local off=0
    [ -f "$OFFSET" ] && off=$(cat "$OFFSET")
    local size
    size=$(wc -c < "$LOG")
    tail -c +"$((off + 1))" "$LOG" | head -c "$((size - off))"
    echo "$size" > "$OFFSET"
}

snapshot() {
    echo
    echo "---- $(date -u +%H:%M:%S) processes (top 12 by CPU), load, memory ----"
    ps -eo pid,ppid,stat,etime,time,pcpu,rss,args --sort=-pcpu 2>/dev/null | head -13 | cut -c1-200
    cat /proc/loadavg 2>/dev/null
    free -m 2>/dev/null | head -2
}

wait_for_end() {  # wait up to $1 seconds for the build to end
    local t=0
    while [ ! -f "$CODE" ] && [ "$t" -lt "$1" ]; do
        sleep 5
        t=$((t + 5))
    done
}

case "${1:-}" in
start)
    shift
    rm -rf "$DIR" && mkdir -p "$DIR"
    : > "$LOG"
    echo "$(date -u +%H:%M:%S) starting: $*"
    # setsid: own session, so that the build is not tied to this RTD command
    setsid bash -c 'log=$0; code=$1; shift; "$@" > "$log" 2>&1; echo $? > "$code.tmp" && mv "$code.tmp" "$code"' \
        "$LOG" "$CODE" "$@" < /dev/null &
    sleep 2
    snapshot
    ;;
monitor)
    wait_for_end "${2:-120}"
    print_new_lines
    if [ -f "$CODE" ]; then
        echo "---- build ended with exit code $(cat "$CODE")"
    else
        snapshot
    fi
    ;;
finish)
    wait_for_end "${2:-120}"
    print_new_lines
    if [ -f "$CODE" ]; then
        echo "---- build ended with exit code $(cat "$CODE")"
        exit "$(cat "$CODE")"
    fi
    snapshot
    echo "---- build did not end in time"
    exit 124
    ;;
*)
    echo "usage: $0 start <command...> | monitor <seconds> | finish <seconds>" >&2
    exit 2
    ;;
esac
