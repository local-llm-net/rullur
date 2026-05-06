//! Rate limiting middleware

use governor::{
    clock::DefaultClock,
    middleware::NoOpMiddleware,
    state::{InMemoryState, NotKeyed},
    Quota, RateLimiter,
};
use std::num::NonZeroU32;
use std::sync::Arc;

/// Rate limiting configuration
#[derive(Debug, Clone)]
pub struct RateLimitConfig {
    /// Whether rate limiting is enabled
    pub enabled: bool,
    /// Requests per second
    pub requests_per_second: u32,
    /// Burst size (max requests in burst)
    pub burst_size: u32,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            requests_per_second: 10,
            burst_size: 20,
        }
    }
}

impl RateLimitConfig {
    /// Create a disabled rate limit config
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            requests_per_second: 0,
            burst_size: 0,
        }
    }

    /// Create a rate limiter from this config
    pub fn create_limiter(
        &self,
    ) -> Option<Arc<RateLimiter<NotKeyed, InMemoryState, DefaultClock, NoOpMiddleware>>> {
        if !self.enabled {
            return None;
        }

        let rps = NonZeroU32::new(self.requests_per_second).unwrap_or(NonZeroU32::new(10).unwrap());
        let burst = NonZeroU32::new(self.burst_size).unwrap_or(NonZeroU32::new(20).unwrap());

        let quota = Quota::per_second(rps).allow_burst(burst);
        Some(Arc::new(RateLimiter::direct(quota)))
    }
}

/// Rate limiter state for middleware
#[derive(Clone)]
pub struct RateLimitState {
    pub limiter: Option<Arc<RateLimiter<NotKeyed, InMemoryState, DefaultClock, NoOpMiddleware>>>,
}

impl RateLimitState {
    pub fn new(config: &RateLimitConfig) -> Self {
        Self {
            limiter: config.create_limiter(),
        }
    }

    pub fn disabled() -> Self {
        Self { limiter: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rate_limit_config_default() {
        let config = RateLimitConfig::default();
        assert!(config.enabled);
        assert_eq!(config.requests_per_second, 10);
        assert_eq!(config.burst_size, 20);
    }

    #[test]
    fn test_rate_limit_config_disabled() {
        let config = RateLimitConfig::disabled();
        assert!(!config.enabled);
    }

    #[test]
    fn test_create_limiter() {
        let config = RateLimitConfig::default();
        let limiter = config.create_limiter();
        assert!(limiter.is_some());
    }

    #[test]
    fn test_create_limiter_disabled() {
        let config = RateLimitConfig::disabled();
        let limiter = config.create_limiter();
        assert!(limiter.is_none());
    }
}
