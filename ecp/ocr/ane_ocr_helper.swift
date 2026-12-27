import Foundation
import Vision
import AppKit

// Persistent Apple Neural Engine Vietnamese OCR helper.
// Reads one image file path per line from stdin, writes one JSON line to stdout.
setbuf(stdout, nil)

while let rawLine = readLine() {
    let path = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
    if path.isEmpty {
        continue
    }
    if path == "__QUIT__" {
        break
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    guard let image = NSImage(contentsOfFile: path),
          let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("{\"ok\":false,\"error\":\"invalid_image\",\"latency_ms\":0.0,\"lines\":[]}")
        fflush(stdout)
        continue
    }

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["vi-VT", "en-US"]

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
        let observations = request.results ?? []
        var items: [[String: Any]] = []
        for obs in observations {
            if let top = obs.topCandidates(1).first {
                items.append([
                    "text": top.string,
                    "confidence": Double(top.confidence)
                ])
            }
        }
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        let payload: [String: Any] = [
            "ok": true,
            "latency_ms": (elapsedMs * 100.0).rounded() / 100.0,
            "lines": items
        ]
        let jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
        if let jsonStr = String(data: jsonData, encoding: .utf8) {
            print(jsonStr)
        } else {
            print("{\"ok\":false,\"error\":\"json_encode\",\"latency_ms\":0.0,\"lines\":[]}")
        }
    } catch {
        print("{\"ok\":false,\"error\":\"vision_failed\",\"latency_ms\":0.0,\"lines\":[]}")
    }
    fflush(stdout)
}
