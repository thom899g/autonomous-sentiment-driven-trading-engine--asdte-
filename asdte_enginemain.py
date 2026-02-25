"""
ASDTE Main Orchestrator
Coordinates all system components with fault-tolerant execution cycles.
"""
import asyncio
import logging
import sys
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import traceback

from data_collector import DataCollector
from sentiment_analyzer import SentimentAnalyzer
from trading_agent import TradingAgent
from risk_manager import RiskManager
from firebase_client import FirebaseClient

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('asdte_engine.log')
    ]
)
logger = logging.getLogger(__name__)

class ASDTEEngine:
    """Main orchestrator for the Autonomous Sentiment-Driven Trading Engine"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._load_default_config()
        self._validate_config()
        
        # Initialize components with dependency injection
        self.firebase_client = FirebaseClient()
        self.data_collector = DataCollector(self.firebase_client)
        self.sentiment_analyzer = SentimentAnalyzer()
        self.risk_manager = RiskManager(self.firebase_client)
        self.trading_agent = TradingAgent(
            firebase_client=self.firebase_client,
            risk_manager=self.risk_manager
        )
        
        # State management
        self.is_running = False
        self.cycle_count = 0
        self.last_successful_run = None
        
        logger.info("ASDTE Engine initialized with configuration: %s", self.config)
    
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration with fallback values"""
        return {
            "trading_interval_minutes": 5,
            "max_position_size_usd": 10000,
            "stop_loss_percent": 2.0,
            "take_profit_percent": 5.0,
            "sentiment_threshold": 0.7,
            "data_sources": ["market", "news", "social"],
            "symbols": ["BTC-USD", "ETH-USD", "SPY"]
        }
    
    def _validate_config(self) -> None:
        """Validate configuration with comprehensive checks"""
        required_keys = ["trading_interval_minutes", "max_position_size_usd"]
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required config key: {key}")
        
        if self.config["trading_interval_minutes"] < 1:
            raise ValueError("Trading interval must be at least 1 minute")
        
        if self.config["max_position_size_usd"] <= 0:
            raise ValueError("Max position size must be positive")
        
        if self.config["stop_loss_percent"] >= self.config["take_profit_percent"]:
            logger.warning("Stop loss percent should be less than take profit percent")
    
    async def run_cycle(self) -> Dict[str, Any]:
        """Execute a single trading cycle with comprehensive error handling"""
        cycle_start = datetime.utcnow()
        self.cycle_count += 1
        cycle_id = f"cycle_{self.cycle_count}_{cycle_start.strftime('%Y%m%d_%H%M%S')}"
        
        logger.info("Starting trading