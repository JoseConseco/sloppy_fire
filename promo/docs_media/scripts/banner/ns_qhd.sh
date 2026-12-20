#!/usr/bin/env bash
# A private Wayland session for the agent's Blender with REAL mouse / keyboard input that never touches the user's desktop or focus:
# KWin (`kwin_wayland --virtual`, a headless compositor) + Blender inside it + scripts/ui_input.py (KWin's org_kde_kwin_fake_input).
#   scripts/nested_session.sh start [file.blend]    picks a free port (9878..) and prints `export BL_AGENT_PORT=N`: export it, every other script reads it.
#                                                   Several agents can each have a session: socket agent-wl-N, state /tmp/nested_session_N, log /tmp/agent_blender_N.log.
#   scripts/nested_session.sh stop                  needs BL_AGENT_PORT: stops THAT session only. Never stop a session you did not start.
#   scripts/nested_session.sh status                with BL_AGENT_PORT: that session; without: all running sessions.
# Needs: kwin_wayland (package kwin), wayland-scanner + a C compiler once (the helper kwin_input is built on first use). Screenshots: bpy.ops.screen.screenshot(filepath=...)
# inside the window (agent_exec.py). Keep this out of the way of the user's Blender instances: own socket, own port.
set -u
here=/home/bartosz/.agents/skills/blender-headless/scripts
run="/run/user/$(id -u)"
used() { ss -ltn 2>/dev/null | grep -q ":$1 "; }
names() {   # everything of a session is named by its port, so sessions of several agents never share a file, a socket or a pid
    port="$1"; sock="${NESTED_SOCKET:-agent-wl-$port}"; state="/tmp/nested_session_$port"; log="/tmp/agent_blender_$port.log"
    if ! [ -d "$state" ] && [ -f /tmp/nested_session/blender.pid ] && ss -ltnp 2>/dev/null | grep ":$port " | grep -q "pid=$(cat /tmp/nested_session/blender.pid),"; then
        sock="${NESTED_SOCKET:-agent-wl}"; state=/tmp/nested_session; log=/tmp/agent_blender.log     # a session started by the older script
    fi
}
tool="$here/kwin_input/kwin_input"
build() {
    [ -x "$tool" ] && return 0
    ( cd "$here/kwin_input" && wayland-scanner client-header fake_input.xml fake_input-client-protocol.h && wayland-scanner private-code fake_input.xml fake_input-protocol.c \
      && cc -O1 -o kwin_input kwin_input.c fake_input-protocol.c $(pkg-config --cflags --libs wayland-client) )
}
case "${1:-status}" in
    start)
        build || { echo "could not build kwin_input"; exit 1; }
        if [ -n "${BL_AGENT_PORT:-}" ]; then
            used "$BL_AGENT_PORT" && { echo "port $BL_AGENT_PORT is already used (another agent's or the user's Blender): unset BL_AGENT_PORT to get a free one. Do NOT stop that session."; exit 1; }
            names "$BL_AGENT_PORT"
        else
            for p in $(seq 9878 9899); do
                if ! used "$p" && ! [ -S "$run/agent-wl-$p" ]; then names "$p"; break; fi
            done
            [ -n "${port:-}" ] || { echo "no free port in 9878-9899 (see: nested_session.sh status)"; exit 1; }
        fi
        mkdir -p "$state"
        if ! [ -S "$run/$sock" ]; then
            env -u HYPRLAND_INSTANCE_SIGNATURE -u HYPRLAND_CMD -u DISPLAY KWIN_WAYLAND_NO_PERMISSION_CHECKS=1 \
                nohup kwin_wayland --virtual --socket "$sock" --width 2560 --height 1440 --no-lockscreen --no-global-shortcuts > "$state/kwin.log" 2>&1 &
            echo $! > "$state/kwin.pid"; sleep 3
        fi
        blend="${2:-}"
        env -u HYPRLAND_INSTANCE_SIGNATURE -u HYPRLAND_CMD -u DISPLAY WAYLAND_DISPLAY="$sock" BL_AGENT_PORT="$port" \
            nohup ${BLENDER:-blender} ${blend:+"$(realpath "$blend")"} --python "$here/_agent_inside.py" > "$log" 2>&1 &
        echo $! > "$state/blender.pid"
        for _ in $(seq 1 40); do used "$port" && { echo "ready: export BL_AGENT_PORT=$port    (KWin socket $sock, log $log)"; exit 0; }; sleep 1; done
        echo "not ready; see $log"; exit 1 ;;
    stop)
        [ -n "${BL_AGENT_PORT:-}" ] || { echo "stop needs BL_AGENT_PORT (the port 'start' printed): only stop the session you started"; exit 1; }
        names "$BL_AGENT_PORT"
        [ -f "$state/blender.pid" ] && kill "$(cat "$state/blender.pid")" 2>/dev/null
        sleep 1
        [ -f "$state/kwin.pid" ] && kill "$(cat "$state/kwin.pid")" 2>/dev/null
        rm -f "$state"/*.pid; echo "stopped (port $port)" ;;
    status)
        if [ -n "${BL_AGENT_PORT:-}" ]; then
            names "$BL_AGENT_PORT"
            used "$port" && echo "blender: listening on $port" || echo "blender: not running on $port"
            [ -S "$run/$sock" ] && echo "kwin: running ($sock)" || echo "kwin: not running"
        else                                             # every session on this machine
            found=0
            for d in /tmp/nested_session /tmp/nested_session_*; do
                [ -f "$d/blender.pid" ] && kill -0 "$(cat "$d/blender.pid")" 2>/dev/null || continue
                p=$(ss -ltnp 2>/dev/null | grep "pid=$(cat "$d/blender.pid")," | grep -oE ":98[0-9]{2} " | head -1 | tr -d ': ')
                echo "session: port ${p:-?}  ($d, started $(date -r "$d/blender.pid" +%H:%M))"; found=1
            done
            [ "$found" = 1 ] || echo "no nested sessions running"
        fi ;;
esac
