use super::*;

#[cfg(test)]
mod cancellation_tests {
    use std::future::pending;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use tokio::sync::{Semaphore, oneshot};
    use tokio::task::yield_now;
    use tokio::time::{advance, pause, timeout};

    use super::*;

    struct DropSignal(Option<oneshot::Sender<()>>);

    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    #[tokio::test]
    async fn receiver_drop_releases_a_silent_response_without_waiting_for_an_event() {
        let (dropped, drop_notice) = oneshot::channel();
        let response = Arc::new(Mutex::new(Some(DropSignal(Some(dropped)))));
        let entered = Arc::new(Semaphore::new(0));
        let rx = run_stream(
            move || {
                let response = response.lock().unwrap().take().unwrap();
                async move { Ok(response) }
            },
            {
                let entered = Arc::clone(&entered);
                move |response, _sender| {
                    let entered = Arc::clone(&entered);
                    async move {
                        let _response = response;
                        entered.add_permits(1);
                        pending::<StreamOutcome>().await
                    }
                }
            },
            RetryPolicy::new(0, false, false, false),
        )
        .await
        .unwrap();
        entered.acquire().await.unwrap().forget();
        drop(rx);
        timeout(Duration::from_secs(1), drop_notice)
            .await
            .expect("cancelling a silent stream must drop its response promptly")
            .unwrap();
    }

    #[tokio::test]
    async fn receiver_closed_before_worker_poll_does_not_start_processing() {
        let calls = Arc::new(AtomicUsize::new(0));
        let rx = run_stream(
            || async { Ok(()) },
            {
                let calls = Arc::clone(&calls);
                move |(), _sender| {
                    let calls = Arc::clone(&calls);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        pending::<StreamOutcome>().await
                    }
                }
            },
            RetryPolicy::new(0, false, false, false),
        )
        .await
        .unwrap();
        drop(rx);
        yield_now().await;
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn receiver_drop_during_retry_backoff_prevents_resending() {
        pause();
        let sends = Arc::new(AtomicUsize::new(0));
        let rx = run_stream(
            {
                let sends = Arc::clone(&sends);
                move || {
                    sends.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                }
            },
            |(), _sender| async { StreamOutcome::FailedEmpty(ProviderError::Connection("test disconnect".into())) },
            RetryPolicy::new(3, false, true, false),
        )
        .await
        .unwrap();
        yield_now().await;
        drop(rx);
        advance(Duration::from_secs(30)).await;
        yield_now().await;
        assert_eq!(sends.load(Ordering::SeqCst), 1, "cancelled streams must not retry");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    async fn reqwest_builder_error() -> reqwest::Error {
        reqwest::Client::new()
            .get("http://")
            .send()
            .await
            .expect_err("invalid URL should fail before request")
    }

    #[tokio::test]
    async fn test_run_stream_retries_failed_empty_then_emits_success() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));
        let process_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, ProviderError>(attempt)
                    }
                }
            },
            {
                let process_count = Arc::clone(&process_count);
                move |attempt, tx| {
                    let process_count = Arc::clone(&process_count);
                    async move {
                        process_count.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into()))
                        } else {
                            tx.send(LlmEvent::TextDelta("ok".into())).await.unwrap();
                            StreamOutcome::Ok
                        }
                    }
                }
            },
            RetryPolicy::new(2, false, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(
            rx.recv().await,
            Some(LlmEvent::TextDelta(text)) if text == "ok"
        ));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 2);
        assert_eq!(process_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_run_stream_retries_http_error_during_resend() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));
        let process_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        match attempt {
                            0 => Ok(0),
                            1 => Err(ProviderError::Http(reqwest_builder_error().await)),
                            _ => Ok(2),
                        }
                    }
                }
            },
            {
                let process_count = Arc::clone(&process_count);
                move |response, tx| {
                    let process_count = Arc::clone(&process_count);
                    async move {
                        process_count.fetch_add(1, Ordering::SeqCst);
                        if response == 0 {
                            StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into()))
                        } else {
                            tx.send(LlmEvent::TextDelta("ok".into())).await.unwrap();
                            StreamOutcome::Ok
                        }
                    }
                }
            },
            RetryPolicy::new(2, false, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(
            rx.recv().await,
            Some(LlmEvent::TextDelta(text)) if text == "ok"
        ));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 3);
        assert_eq!(process_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_run_stream_retries_5xx_during_empty_stream_resend_when_enabled() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));
        let process_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        match attempt {
                            0 => Ok(0),
                            1 | 2 => Err(ProviderError::Api {
                                status: 503,
                                message: "busy".into(),
                            }),
                            _ => Ok(3),
                        }
                    }
                }
            },
            {
                let process_count = Arc::clone(&process_count);
                move |response, tx| {
                    let process_count = Arc::clone(&process_count);
                    async move {
                        process_count.fetch_add(1, Ordering::SeqCst);
                        if response == 0 {
                            StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into()))
                        } else {
                            tx.send(LlmEvent::TextDelta("ok".into())).await.unwrap();
                            StreamOutcome::Ok
                        }
                    }
                }
            },
            RetryPolicy::new(2, false, true, true),
        )
        .await
        .unwrap();

        assert!(matches!(
            rx.recv().await,
            Some(LlmEvent::TextDelta(text)) if text == "ok"
        ));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 4);
        assert_eq!(process_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_run_stream_does_not_retry_5xx_during_empty_stream_resend_when_disabled() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));
        let process_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            Ok(())
                        } else {
                            Err(ProviderError::Api {
                                status: 503,
                                message: "busy".into(),
                            })
                        }
                    }
                }
            },
            {
                let process_count = Arc::clone(&process_count);
                move |(), _tx| {
                    let process_count = Arc::clone(&process_count);
                    async move {
                        process_count.fetch_add(1, Ordering::SeqCst);
                        StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into()))
                    }
                }
            },
            RetryPolicy::new(2, false, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(rx.recv().await, Some(LlmEvent::Error(_))));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 2);
        assert_eq!(process_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_run_stream_stops_on_non_retryable_resend_error() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));
        let process_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            Ok(())
                        } else {
                            Err(ProviderError::Api {
                                status: 401,
                                message: "unauthorized".into(),
                            })
                        }
                    }
                }
            },
            {
                let process_count = Arc::clone(&process_count);
                move |(), _tx| {
                    let process_count = Arc::clone(&process_count);
                    async move {
                        process_count.fetch_add(1, Ordering::SeqCst);
                        StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into()))
                    }
                }
            },
            RetryPolicy::new(2, false, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(rx.recv().await, Some(LlmEvent::Error(_))));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 2);
        assert_eq!(process_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_run_stream_does_not_retry_failed_partial() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        send_count.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, ProviderError>(())
                    }
                }
            },
            move |(), _tx| async move { StreamOutcome::FailedPartial(ProviderError::Connection("disconnect".into())) },
            RetryPolicy::new(2, false, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(rx.recv().await, Some(LlmEvent::Error(_))));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_run_stream_retries_initial_connect_when_enabled() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            Err(ProviderError::Connection("connection refused".into()))
                        } else {
                            Ok(())
                        }
                    }
                }
            },
            move |(), tx| async move {
                tx.send(LlmEvent::TextDelta("connected".into())).await.unwrap();
                StreamOutcome::Ok
            },
            RetryPolicy::new(2, true, true, false),
        )
        .await
        .unwrap();

        assert!(matches!(
            rx.recv().await,
            Some(LlmEvent::TextDelta(text)) if text == "connected"
        ));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_run_stream_retries_initial_5xx_when_enabled() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        let attempt = send_count.fetch_add(1, Ordering::SeqCst);
                        if attempt < 2 {
                            Err(ProviderError::Api {
                                status: 503,
                                message: "busy".into(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                }
            },
            move |(), tx| async move {
                tx.send(LlmEvent::TextDelta("connected".into())).await.unwrap();
                StreamOutcome::Ok
            },
            RetryPolicy::new(2, false, true, true),
        )
        .await
        .unwrap();

        assert!(matches!(
            rx.recv().await,
            Some(LlmEvent::TextDelta(text)) if text == "connected"
        ));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn auto_primary_skips_backoff_only_for_first_stream() {
        tokio::time::pause();
        let count = Arc::new(AtomicU32::new(0));
        let request = || {
            let count = count.clone();
            run_stream(
                move || {
                    count.fetch_add(1, Ordering::SeqCst);
                    async {
                        Err::<(), _>(ProviderError::Api {
                            status: 502,
                            message: "unavailable".into(),
                        })
                    }
                },
                |(), _| async { StreamOutcome::Ok },
                RetryPolicy::new(2, true, true, true),
            )
        };
        crate::retry::with_initial_model_fallback(async {
            let start = tokio::time::Instant::now();
            assert!(matches!(request().await, Err(ProviderError::Api { status: 502, .. })));
            assert_eq!(count.load(Ordering::SeqCst), 1);
            assert_eq!(start.elapsed(), Duration::ZERO);
            assert!(request().await.is_err());
            assert_eq!(count.load(Ordering::SeqCst), 7);
        })
        .await;
    }

    #[tokio::test]
    async fn test_run_stream_does_not_retry_initial_5xx_when_disabled() {
        let send_count = Arc::new(AtomicU32::new(0));

        let result = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        send_count.fetch_add(1, Ordering::SeqCst);
                        Err::<(), _>(ProviderError::Api {
                            status: 503,
                            message: "busy".into(),
                        })
                    }
                }
            },
            move |(), _tx| async move { StreamOutcome::Ok },
            RetryPolicy::new(2, false, true, false),
        )
        .await;

        assert!(matches!(result.unwrap_err(), ProviderError::Api { status: 503, .. }));
        assert_eq!(send_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_run_stream_does_not_retry_initial_connect_when_disabled() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));

        let result = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        send_count.fetch_add(1, Ordering::SeqCst);
                        Err::<(), _>(ProviderError::Connection("connection refused".into()))
                    }
                }
            },
            move |(), _tx| async move { StreamOutcome::Ok },
            RetryPolicy::new(2, false, true, false),
        )
        .await;

        assert!(matches!(result, Err(ProviderError::Connection(_))));
        assert_eq!(send_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_run_stream_respects_can_resign_false() {
        tokio::time::pause();

        let send_count = Arc::new(AtomicU32::new(0));

        let mut rx = run_stream(
            {
                let send_count = Arc::clone(&send_count);
                move || {
                    let send_count = Arc::clone(&send_count);
                    async move {
                        send_count.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, ProviderError>(())
                    }
                }
            },
            move |(), _tx| async move { StreamOutcome::FailedEmpty(ProviderError::Connection("disconnect".into())) },
            RetryPolicy::new(2, false, false, false),
        )
        .await
        .unwrap();

        assert!(matches!(rx.recv().await, Some(LlmEvent::Error(_))));
        assert!(rx.recv().await.is_none());
        assert_eq!(send_count.load(Ordering::SeqCst), 1);
    }
}
