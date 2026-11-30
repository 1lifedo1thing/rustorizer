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
    assert!(studio_body.contains("Pipeline Settings"), "{studio_body}");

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
