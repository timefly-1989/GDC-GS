set -eu
W="$1"
exec >"$W/start.log" 2>&1
bash "$W/env.sh" 1 scripts/prepare_metric3d_normals.py --repo repos/DP-GS/Metric3D --checkpoint weights/metric_depth_vit_large_800k.pth --input "$W/input" --cache "$W/normals" --receipt "$W/normals.json"
for i in 0 1; do
 (bash "$W/env.sh" "$i" "$W/warm.py" "$i" 2 && bash "$W/env.sh" "$i" "$W/queue_rock.py" "$i") >"$W/run$i.log" 2>&1 &
done
wait
