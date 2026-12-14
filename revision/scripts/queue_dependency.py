"""Wait for a named running worker, independent of whether its experiment succeeded."""
from pathlib import Path
import time
def wait_for_process(pid,script):
 if pid is None:return
 while True:
  try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
  except FileNotFoundError:return
  if script not in cmd:return
  time.sleep(15)
