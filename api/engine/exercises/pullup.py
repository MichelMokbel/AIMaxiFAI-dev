"""
Pullup exercise analyzer.
"""

from typing import Dict, Any
from loguru import logger


class PullupExercise:
    """Pullup exercise analyzer"""
    
    def __init__(self, config: Dict[str, Any], fps: float = 30.0):
        """
        Initialize the pullup analyzer.
        
        Args:
            config: Configuration dictionary
            fps: Video frames per second
        """
        self.config = config
        self.fps = fps
        self.successful_reps = 0
        self.unsuccessful_reps = 0
        self.total_reps = 0
        self.state = "down"  # "up", "down"
        logger.info("Pullup exercise analyzer initialized")