use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use base64::Engine;
use std::future::poll_fn;
use std::path::Path;
use tower::Service;
use vector_api::build_router;

async fn call_app(app: &mut axum::Router, req: Request<Body>) -> (StatusCode, String) {
    poll_fn(|cx| Service::<Request<Body>>::poll_ready(app, cx))
        .await
        .unwrap();
    let resp = Service::<Request<Body>>::call(app, req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn health_and_json_vectorize_endpoints_work() {
    let mut app = build_router();

    let (ui_status, ui_body) = call_app(
        &mut app,
        Request::builder()
            .method("GET")
            .uri("/")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(ui_status, StatusCode::OK);
    assert!(ui_body.contains("Rustorizer"), "{ui_body}");

    let (studio_status, studio_body) = call_app(
        &mut app,
        Request::builder()
            .method("GET")
            .uri("/studio")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(studio_status, StatusCode::OK);
    assert!(studio_body.contains("Settings"), "{studio_body}");

    for (uri, needle) in [
        ("/docs", "<!DOCTYPE html"),
        ("/changelog", "Smart color cleanup"),
        ("/changelog/releases.json", "v0.0.1"),
        ("/robots.txt", "Sitemap:"),
        ("/sitemap.xml", "<urlset"),
        ("/site.webmanifest", "Rustorizer"),
    ] {
        let (st, body) = call_app(
            &mut app,
            Request::builder().method("GET").uri(uri).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "GET {uri}");
        assert!(body.contains(needle), "GET {uri} missing {needle}");
    }

    let font_res = call_app(
        &mut app,
        Request::builder()
            .method("GET")
            .uri("/font/SaansVariable.woff2")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(font_res.0, StatusCode::OK);

    let (status, body) = call_app(
        &mut app,
        Request::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains(r#""status":"ok""#), "{body}");

    let png_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("site/input/1hp2XxaKktBaRC/XuWNp1I0zha0oWUeaMhNOqUtLGX.png");
    let (png_bytes, expected_vb) = if png_path.exists() {
        (std::fs::read(&png_path).unwrap(), "0 0 2580 2700")
    } else {
        let mut img = image::RgbaImage::from_pixel(32, 32, image::Rgba([255, 255, 255, 255]));
        for y in 8..24 {
            for x in 8..24 {
                img.put_pixel(x, y, image::Rgba([20, 90, 220, 255]));
            }
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        (buf, "0 0 320 320")
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    let payload = format!(
        r#"{{"image_base64":"{}","options":{{"algorithm":"overlap","format":"svg"}}}}"#,
        b64
    );

    let (status, svg_body) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize/json")
            .header("content-type", "application/json")
            .body(Body::from(payload))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{svg_body}");
    assert!(svg_body.contains("<svg"), "{svg_body}");
    assert!(svg_body.contains(expected_vb), "{svg_body}");

    let pal_payload = format!(r#"{{"image_base64":"{}","counts":[2,4]}}"#, b64);
    let (p_status, pal_body) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/palettes")
            .header("content-type", "application/json")
            .body(Body::from(pal_payload))
            .unwrap(),
    )
    .await;
    assert_eq!(p_status, StatusCode::OK, "{pal_body}");
    assert!(pal_body.contains(r#""palettes":"#), "{pal_body}");
}

#[tokio::test]
async fn multipart_vectorize_and_error_responses_work() {
    let mut app = build_router();

    // Missing file field returns 400 BAD_REQUEST.
    let boundary = "----rustorizerbound123";
    let empty_mp = format!("--{boundary}--\r\n");
    let (bad_mp_status, bad_mp_body) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(empty_mp))
            .unwrap(),
    )
    .await;
    assert_eq!(bad_mp_status, StatusCode::BAD_REQUEST, "{bad_mp_body}");

    // Invalid base64 JSON returns 400 BAD_REQUEST.
    let (bad_json_status, _) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize/json")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"image_base64":"!!!not-base64!!!"}"#))
            .unwrap(),
    )
    .await;
    assert_eq!(bad_json_status, StatusCode::BAD_REQUEST);

    // Valid PNG upload via multipart returns JSON document with layers & colors.
    let mut png_bytes = Vec::new();
    let img = image::RgbaImage::from_pixel(40, 40, image::Rgba([20, 120, 220, 255]));
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();

    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"format\":\"json\"}}\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&png_bytes);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let (ok_status, ok_body) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(mp_body))
            .unwrap(),
    )
    .await;
    assert_eq!(ok_status, StatusCode::OK, "{ok_body}");
    assert!(ok_body.contains(r#""svg":"#), "{ok_body}");

    // Payload > 2 MiB and < 20 MiB must pass DefaultBodyLimit and reach handler validation (400 vs 413).
    let big_b64 = "A".repeat(3 * 1024 * 1024);
    let big_json = format!(r#"{{"image_base64":"{big_b64}"}}"#);
    let (over_2m_status, _) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize/json")
            .header("content-type", "application/json")
            .body(Body::from(big_json))
            .unwrap(),
    )
    .await;
    assert_eq!(over_2m_status, StatusCode::BAD_REQUEST);

    // Truncated multipart options stream after valid file field must reject with 400 instead of 200 defaults.
    let mut corrupt_mp = Vec::new();
    corrupt_mp.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    corrupt_mp.extend_from_slice(&png_bytes);
    corrupt_mp.extend_from_slice(
        format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"format\":\"svg\",\"bad\":").as_bytes(),
    );
    let (corrupt_status, _) = call_app(
        &mut app,
        Request::builder()
            .method("POST")
            .uri("/v1/vectorize")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(corrupt_mp))
            .unwrap(),
    )
    .await;
    assert_eq!(corrupt_status, StatusCode::BAD_REQUEST);
}
