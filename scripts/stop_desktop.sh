#!/bin/bash
# stop_desktop.sh — Stop all noVNC/VNC/desktop processes
echo "==> Stopping noVNC desktop session..."
pkill -f websockify 2>/dev/null && echo "  stopped: websockify (noVNC)" || echo "  (websockify not running)"
pkill -f x11vnc    2>/dev/null && echo "  stopped: x11vnc" || echo "  (x11vnc not running)"
pkill -f xfce4-session 2>/dev/null && echo "  stopped: xfce4-session" || echo "  (xfce4 not running)"
pkill -f "Xvfb :1" 2>/dev/null && echo "  stopped: Xvfb" || echo "  (Xvfb not running)"
echo "==> All stopped."
