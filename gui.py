import sys
import os

# Add src to path for direct execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from blobstpg.gui_pygame import main


if __name__ == "__main__":
    main()
