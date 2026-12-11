#!/bin/bash
if [ "$NC_FAKE_MODE" = self-kill ]; then
  kill -KILL -- "-$$"
fi
if [ "$NC_FAKE_MODE" = orphan ] || [ "$NC_FAKE_MODE" = timeout ]; then
  printf '%s\n' "$$" > "$NC_FAKE_MARKER"
  exec sleep 30
fi
printf 'first output\nsecond output\n'
