ROS_DOMAIN_ID=43 scripts/vla_policy_qwen.sh \
  --ckpt runs/vla_qwen_field/best.pt \
  --max-v 0.45 --max-w 0.4 --cruise-v 0.4 --verbose
