# DEBUG Logging Troubleshooting Guide

## Problem: DEBUG logs not showing in VM

### Step 1: Verify Environment Variable is Set

**On your VM, check if the environment variable is set:**

```bash
# Check in docker-compose
docker compose exec wuchat-rag env | grep WUCHAT_LOG_LEVEL

# Should show: WUCHAT_LOG_LEVEL=DEBUG
```

**If it shows "INFO" or is not set:**

1. Check your `.env` file on the VM:
   ```bash
   cat .env | grep WUCHAT_LOG_LEVEL
   ```
   
   Should show:
   ```bash
   WUCHAT_LOG_LEVEL=DEBUG
   ```

2. Make sure there are no spaces around the `=` sign:
   ```bash
   # ✅ Correct
   WUCHAT_LOG_LEVEL=DEBUG
   
   # ❌ Wrong (will not work)
   WUCHAT_LOG_LEVEL = DEBUG
   WUCHAT_LOG_LEVEL= DEBUG
   WUCHAT_LOG_LEVEL =DEBUG
   ```

### Step 2: Restart Container After Setting Environment Variable

**After updating `.env` file, you MUST restart the container:**

```bash
# Stop and remove container
docker compose down

# Rebuild (to pick up any code changes)
docker compose build

# Start container (will read .env file)
docker compose up -d

# Wait a few seconds for startup
sleep 5

# Check logs for startup messages
docker compose logs wuchat-rag | grep -E "STARTUP|Logging configured|DEBUG.*ENABLED"
```

### Step 3: Check Startup Logs

**Look for these messages in the startup logs:**

```bash
docker compose logs wuchat-rag | head -20
```

You should see:
```
[STARTUP] Log level set to: DEBUG (Python level: DEBUG)
[STARTUP] Environment variable WUCHAT_LOG_LEVEL: DEBUG
[STARTUP] Settings.LOG_LEVEL: DEBUG
[STARTUP] Actual Python log level: DEBUG
[STARTUP] Root logger level: DEBUG
[STARTUP] API server logger level: DEBUG
```

If you see `INFO` instead of `DEBUG`, the environment variable is not being read correctly.

### Step 4: Test DEBUG Logging

**Use the debug endpoint to test:**

```bash
curl http://localhost:8501/api/debug/log-level | python3 -m json.tool
```

**Check the container logs for DEBUG messages:**

```bash
docker compose logs wuchat-rag | grep -i "DEBUG.*message"
```

You should see:
```
DEBUG: This is a DEBUG level message - you should see this if DEBUG is enabled
```

### Step 5: Check All Logs in Real-Time

**Follow logs in real-time to see all DEBUG messages:**

```bash
docker compose logs -f wuchat-rag
```

Then make a request to `/api/ask` and you should see detailed DEBUG logs.

### Step 6: Verify Environment Variable in Container

**Check what the container actually sees:**

```bash
docker compose exec wuchat-rag printenv | grep WUCHAT_LOG_LEVEL
```

**Check the Python process sees it:**

```bash
docker compose exec wuchat-rag python -c "
import os
print('WUCHAT_LOG_LEVEL from env:', os.getenv('WUCHAT_LOG_LEVEL', 'NOT SET'))
from wuchat_rag.config import settings
print('Settings.LOG_LEVEL:', settings.LOG_LEVEL)
"
```

### Common Issues and Fixes

#### Issue 1: Environment variable not in .env file
**Fix:** Add `WUCHAT_LOG_LEVEL=DEBUG` to your `.env` file

#### Issue 2: Container not restarted after .env change
**Fix:** Run `docker compose down && docker compose up -d`

#### Issue 3: docker-compose.yml not reading .env
**Fix:** Make sure `.env` file is in the same directory as `docker-compose.yml`

#### Issue 4: Case sensitivity
**Fix:** Use `DEBUG` (uppercase) in `.env`, it will be converted to lowercase for uvicorn

#### Issue 5: Old container image
**Fix:** Rebuild the container: `docker compose build && docker compose up -d`

### Quick Test Script

Run this on your VM to test everything:

```bash
#!/bin/bash
echo "=== Checking DEBUG Logging Configuration ==="

# 1. Check .env file
echo "1. Checking .env file:"
grep WUCHAT_LOG_LEVEL .env || echo "  ❌ WUCHAT_LOG_LEVEL not found in .env"

# 2. Check container environment
echo "2. Checking container environment:"
docker compose exec wuchat-rag printenv | grep WUCHAT_LOG_LEVEL || echo "  ❌ Not set in container"

# 3. Check startup logs
echo "3. Checking startup logs:"
docker compose logs wuchat-rag | grep -E "STARTUP.*Log level|Logging configured" | tail -5

# 4. Test debug endpoint
echo "4. Testing debug endpoint:"
curl -s http://localhost:8501/api/debug/log-level | python3 -m json.tool | grep -E "configured_log_level|is_debug_enabled"

# 5. Check for DEBUG messages in logs
echo "5. Checking for DEBUG messages:"
docker compose logs wuchat-rag | grep -i "DEBUG.*ENABLED" | tail -1 || echo "  ❌ No DEBUG messages found"
```

Save this as `test_debug.sh`, make it executable (`chmod +x test_debug.sh`), and run it.

