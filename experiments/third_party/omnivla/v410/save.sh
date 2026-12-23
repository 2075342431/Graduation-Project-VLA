set -eo pipefail
cd "$R"
ssh act "docker exec -w /workspace/nav-platform/data/qa/v410_1222 isaac-sim-601 tar czf - --exclude=__pycache__ --exclude=features $*"|tar xzf -
