#!/usr/bin/env bash
# Finish milk, LIBERO-10 task 06, then LIBERO-goal wine on cabinet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MILK_PID=${1:?Pass the PID of the current milk run}
MILK_NAME=07_pick_up_the_milk_and_place_it_in_the_basket
MILK_OUT="$HERE/libero_twin_scene/$MILK_NAME"
echo "[queue] Waiting for milk run PID $MILK_PID"
while kill -0 "$MILK_PID" 2>/dev/null; do
    sleep 30
done
if [[ ! -f "$MILK_OUT/scene_bg/composite/composite_input.png" ||
      ! -f "$HERE/libero_twin_scene/packages/$MILK_NAME.zip" ]]; then
    echo "[queue] Milk run ended before completion; resuming cached stages"
    "$HERE/run_libero_object_milk.sh"
fi
test -f "$MILK_OUT/scene_bg/composite/composite_input.png"
test -f "$HERE/libero_twin_scene/packages/$MILK_NAME.zip"
echo "[queue] Milk complete; starting LIBERO-10 task 06 (no robot, original agentview)"
"$HERE/run_libero10_06_agentview.sh"
TASK_NAME=06_LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate
test -f "$HERE/libero_twin_scene/$TASK_NAME/scene_bg/composite/composite_input.png"
test -f "$HERE/libero_twin_scene/packages/$TASK_NAME.zip"
echo "[queue] Task 06 complete; starting LIBERO-goal wine on cabinet"
"$HERE/run_libero_goal_wine_agentview.sh"
WINE_NAME=02_put_the_wine_bottle_on_top_of_the_cabinet
test -f "$HERE/libero_twin_scene/$WINE_NAME/scene_bg/composite/composite_input.png"
test -f "$HERE/libero_twin_scene/packages/$WINE_NAME.zip"
echo "[queue] All three scenes completed"
