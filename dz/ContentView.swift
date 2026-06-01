import SwiftUI
import AVFoundation
import Vision
import CoreImage
import CoreImage.CIFilterBuiltins
import PhotosUI
import Combine

// MARK: - Models

struct SavedPerson: Codable, Identifiable {
    var id: UUID
    var name: String
    var vector: [Float]
}

struct BackgroundImage: Identifiable, Codable {
    var id = UUID()
    let imageData: Data
}

class AppSettings: ObservableObject {
    static let shared = AppSettings()
    
    @AppStorage("recognitionThreshold") var recognitionThreshold: Double = 1.1
    @AppStorage("vectorSmoothingAlpha") var vectorSmoothingAlpha: Double = 0.3
    @AppStorage("cropMargin") var cropMargin: Double = 0.2
    
    func resetToDefaults() {
        recognitionThreshold = 1.1
        vectorSmoothingAlpha = 0.3
        cropMargin = 0.2
    }
}

struct TrackedFace: Identifiable {
    var id: Int
    var rect: CGRect // Normalized rect (0...1)
    var name: String
    var timeSinceLastSeen: Int
    var currentVector: [Float]
}

// MARK: - Database Manager

class DatabaseManager {
    static let shared = DatabaseManager()
    private let defaults = UserDefaults.standard
    private let peopleKey = "saved_people_json"
    private let bgKey = "saved_bgs_json"
    
    var people: [SavedPerson] = []
    var backgrounds: [BackgroundImage] = []
    
    init() {
        loadData()
    }
    
    private func loadData() {
        if let data = defaults.data(forKey: peopleKey),
           let decoded = try? JSONDecoder().decode([SavedPerson].self, from: data) {
            self.people = decoded
        }
        if let data = defaults.data(forKey: bgKey),
           let decoded = try? JSONDecoder().decode([BackgroundImage].self, from: data) {
            self.backgrounds = decoded
        }
    }
    
    private func saveData() {
        if let data = try? JSONEncoder().encode(people) {
            defaults.set(data, forKey: peopleKey)
        }
        if let data = try? JSONEncoder().encode(backgrounds) {
            defaults.set(data, forKey: bgKey)
        }
    }
    
    func savePerson(name: String, vector: [Float]) {
        let person = SavedPerson(id: UUID(), name: name, vector: vector)
        people.append(person)
        saveData()
    }
    
    func removePerson(id: UUID) {
        people.removeAll { $0.id == id }
        saveData()
    }
    
    func addBackground(image: UIImage) {
        if let data = image.jpegData(compressionQuality: 0.8) {
            let bg = BackgroundImage(imageData: data)
            backgrounds.append(bg)
            saveData()
        }
    }
    
    func removeBackground(id: UUID) {
        backgrounds.removeAll { $0.id == id }
        saveData()
    }
    
    func identify(vector: [Float]) -> String? {
        if vector.isEmpty || people.isEmpty { return nil }
        var bestMatch: String? = nil
        var minDistance: Float = 10.0 // Threshold
        
        for person in people {
            let dist = euclideanDistance(vector, person.vector)
            if dist < minDistance {
                minDistance = dist
                bestMatch = person.name
            }
        }
        let threshold = Float(AppSettings.shared.recognitionThreshold)
        return minDistance < threshold ? bestMatch : nil
    }
    
    private func euclideanDistance(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return Float.infinity }
        var sum: Float = 0
        for i in 0..<a.count {
            let diff = a[i] - b[i]
            sum += diff * diff
        }
        return sqrt(sum)
    }
}

// MARK: - Person Tracker

class PersonTracker {
    var tracks: [TrackedFace] = []
    private var nextId = 1
    
    // EMA alphas
    private let alphaRect: CGFloat = 0.65
    
    func update(detectedFaces: [(rect: CGRect, vector: [Float])]) {
        var newTracks: [TrackedFace] = []
        var unassignedDetections = detectedFaces
        
        // 1. Try to match existing tracks
        for var track in tracks {
            var bestMatchIdx: Int?
            var bestIoU: CGFloat = 0.25 // Threshold >= 0.25
            
            for (i, detection) in unassignedDetections.enumerated() {
                let iou = computeIoU(track.rect, detection.rect)
                if iou > bestIoU {
                    bestIoU = iou
                    bestMatchIdx = i
                }
            }
            
            if let idx = bestMatchIdx {
                // Match found
                let detection = unassignedDetections[idx]
                
                // EMA smoothing for rect
                track.rect = smoothRect(old: track.rect, new: detection.rect, alpha: alphaRect)
                
                // EMA smoothing for vector (reduces noise)
                let alphaVec = Float(AppSettings.shared.vectorSmoothingAlpha)
                var smoothedVec = [Float]()
                var norm: Float = 0.0
                for i in 0..<detection.vector.count {
                    let val = alphaVec * detection.vector[i] + (1.0 - alphaVec) * track.currentVector[i]
                    smoothedVec.append(val)
                    norm += val * val
                }
                norm = sqrt(norm)
                if norm > 0 {
                    for i in 0..<smoothedVec.count {
                        smoothedVec[i] /= norm
                    }
                }
                track.currentVector = smoothedVec
                track.timeSinceLastSeen = 0
                
                // Re-identify if name is Person X
                if track.name == "Person X", let name = DatabaseManager.shared.identify(vector: track.currentVector) {
                    track.name = name
                }
                
                newTracks.append(track)
                unassignedDetections.remove(at: idx)
            } else {
                // No match, Track retention up to 3 frames
                track.timeSinceLastSeen += 1
                if track.timeSinceLastSeen <= 3 {
                    newTracks.append(track)
                }
            }
        }
        
        // 2. Create new tracks for unassigned detections
        for detection in unassignedDetections {
            let name = DatabaseManager.shared.identify(vector: detection.vector) ?? "Person X"
            let track = TrackedFace(id: nextId, rect: detection.rect, name: name, timeSinceLastSeen: 0, currentVector: detection.vector)
            nextId += 1
            newTracks.append(track)
        }
        
        self.tracks = newTracks
    }
    
    private func computeIoU(_ r1: CGRect, _ r2: CGRect) -> CGFloat {
        let intersection = r1.intersection(r2)
        if intersection.isNull { return 0 }
        let interArea = intersection.width * intersection.height
        let unionArea = r1.width * r1.height + r2.width * r2.height - interArea
        return unionArea > 0 ? interArea / unionArea : 0
    }
    
    private func smoothRect(old: CGRect, new: CGRect, alpha: CGFloat) -> CGRect {
        let x = old.origin.x * (1 - alpha) + new.origin.x * alpha
        let y = old.origin.y * (1 - alpha) + new.origin.y * alpha
        let w = old.size.width * (1 - alpha) + new.size.width * alpha
        let h = old.size.height * (1 - alpha) + new.size.height * alpha
        return CGRect(x: x, y: y, width: w, height: h)
    }
}

// MARK: - Camera Service

class CameraService: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var processedFrame: CGImage?
    @Published var trackedFaces: [TrackedFace] = []
    
    var currentBackgroundId: UUID? = nil {
        didSet {
            updateCachedBackground()
        }
    }
    
    private var cachedBackgroundImage: CIImage?
    private var segmentationRequest: Any?
    private var facenetModel: MLModel?
    
    @Published var isPaused = false
    
    private func updateCachedBackground() {
        guard let bgId = currentBackgroundId,
              let bgData = DatabaseManager.shared.backgrounds.first(where: { $0.id == bgId })?.imageData,
              let bgUIImage = UIImage(data: bgData),
              let bgCIImage = CIImage(image: bgUIImage) else {
            cachedBackgroundImage = nil
            return
        }
        cachedBackgroundImage = bgCIImage
    }
    
    private let captureSession = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let context = CIContext()
    
    private let tracker = PersonTracker()
    
    private var isConfigured = false
    
    override init() {
        super.init()
        setupCamera()
    }
    
    func start() {
        if isConfigured && !captureSession.isRunning {
            DispatchQueue.global(qos: .background).async {
                self.captureSession.startRunning()
            }
        }
    }
    
    func stop() {
        if captureSession.isRunning {
            captureSession.stopRunning()
        }
    }
    
    private func setupCamera() {
        captureSession.beginConfiguration()
        captureSession.sessionPreset = .vga640x480
        
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
              let input = try? AVCaptureDeviceInput(device: device),
              captureSession.canAddInput(input) else {
            captureSession.commitConfiguration()
            return
        }
        
        captureSession.addInput(input)
        
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "videoQueue"))
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)]
        
        if captureSession.canAddOutput(videoOutput) {
            captureSession.addOutput(videoOutput)
        }
        
        // Fix orientation for front camera
        if let connection = videoOutput.connection(with: .video) {
            if connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }
            if connection.isVideoMirroringSupported {
                connection.isVideoMirrored = true
            }
        }
        
        captureSession.commitConfiguration()
        isConfigured = true
        
        if #available(iOS 15.0, *) {
            let req = VNGeneratePersonSegmentationRequest()
            req.qualityLevel = .balanced
            req.outputPixelFormat = kCVPixelFormatType_OneComponent8
            self.segmentationRequest = req
        }
        
        if let url = Bundle.main.url(forResource: "Facenet6", withExtension: "mlmodelc"),
           let model = try? MLModel(contentsOf: url) {
            self.facenetModel = model
        }
    }
    
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !isPaused else { return }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        
        var finalImage = ciImage
        
        // 1. Background Segmentation
        if let bgCIImage = cachedBackgroundImage {
            
            if #available(iOS 15.0, *), let request = segmentationRequest as? VNGeneratePersonSegmentationRequest {
                
                let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
                try? handler.perform([request])
                
                if let maskPixelBuffer = request.results?.first?.pixelBuffer {
                    let maskImage = CIImage(cvPixelBuffer: maskPixelBuffer)
                    
                    // Scale background to fill
                    let scaleX = ciImage.extent.width / bgCIImage.extent.width
                    let scaleY = ciImage.extent.height / bgCIImage.extent.height
                    let scale = max(scaleX, scaleY)
                    let scaledBg = bgCIImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                    
                    let tx = (scaledBg.extent.width - ciImage.extent.width) / 2.0
                    let ty = (scaledBg.extent.height - ciImage.extent.height) / 2.0
                    let croppedBg = scaledBg.transformed(by: CGAffineTransform(translationX: -tx, y: -ty)).cropped(to: ciImage.extent)
                    
                    // Scale mask to match ciImage
                    let maskScaleX = ciImage.extent.width / maskImage.extent.width
                    let maskScaleY = ciImage.extent.height / maskImage.extent.height
                    let scaledMask = maskImage.transformed(by: CGAffineTransform(scaleX: maskScaleX, y: maskScaleY))
                    
                    let filter = CIFilter.blendWithMask()
                    filter.inputImage = ciImage
                    filter.backgroundImage = croppedBg
                    filter.maskImage = scaledMask
                    
                    if let output = filter.outputImage {
                        finalImage = output.cropped(to: ciImage.extent)
                    }
                }
            }
        }
        
        // 2. Face Detection & Tracking
        let faceRequest = VNDetectFaceLandmarksRequest { [weak self] request, error in
            guard let results = request.results as? [VNFaceObservation], let self = self else { return }
            
            var detected: [(CGRect, [Float])] = []
            for face in results {
                let vector = self.extractFeatureVector(from: face, in: ciImage)
                // Vision returns bounding box in normalized coordinates with origin at bottom-left
                // Convert to SwiftUI coordinates (origin top-left)
                let rect = CGRect(
                    x: face.boundingBox.origin.x,
                    y: 1.0 - face.boundingBox.origin.y - face.boundingBox.height,
                    width: face.boundingBox.width,
                    height: face.boundingBox.height
                )
                detected.append((rect, vector))
            }
            
            DispatchQueue.main.async {
                self.tracker.update(detectedFaces: detected)
                self.trackedFaces = self.tracker.tracks
            }
        }
        
        let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
        try? handler.perform([faceRequest])
        
        // 3. Render
        if let cgImage = context.createCGImage(finalImage, from: finalImage.extent) {
            DispatchQueue.main.async {
                self.processedFrame = cgImage
            }
        }
    }
    
    private func extractFeatureVector(from observation: VNFaceObservation, in ciImage: CIImage) -> [Float] {
        guard let model = facenetModel else {
            // Fallback to landmarks
            guard let landmarks = observation.landmarks,
                  let points = landmarks.allPoints?.normalizedPoints else { return [] }
            var vector: [Float] = []
            for point in points {
                vector.append(Float(point.x - 0.5))
                vector.append(Float(point.y - 0.5))
            }
            return vector
        }
        
        let width = ciImage.extent.width
        let height = ciImage.extent.height
        var rect = CGRect(
            x: observation.boundingBox.origin.x * width,
            y: (1.0 - observation.boundingBox.origin.y - observation.boundingBox.height) * height,
            width: observation.boundingBox.width * width,
            height: observation.boundingBox.height * height
        )
        
        // Add margin to match MTCNN-style crops used in FaceNet
        let marginSetting = CGFloat(AppSettings.shared.cropMargin)
        let marginX = rect.width * marginSetting
        let marginY = rect.height * marginSetting
        rect = rect.insetBy(dx: -marginX, dy: -marginY)
        
        // Clamp to image bounds
        rect.origin.x = max(0, rect.origin.x)
        rect.origin.y = max(0, rect.origin.y)
        if rect.maxX > width { rect.size.width = width - rect.origin.x }
        if rect.maxY > height { rect.size.height = height - rect.origin.y }
        
        let croppedCIImage = ciImage.cropped(to: rect)
        
        let scaleX = 160.0 / croppedCIImage.extent.width
        let scaleY = 160.0 / croppedCIImage.extent.height
        let scaledCIImage = croppedCIImage.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
        
        let tx = -scaledCIImage.extent.origin.x
        let ty = -scaledCIImage.extent.origin.y
        let finalScaledImage = scaledCIImage.transformed(by: CGAffineTransform(translationX: tx, y: ty))
        
        guard let cgImage = context.createCGImage(finalScaledImage, from: CGRect(x: 0, y: 0, width: 160, height: 160)) else {
            return []
        }
        
        guard let multiArray = try? MLMultiArray(shape: [1, 160, 160, 3], dataType: .float32) else { return [] }
        
        var pixelData = [UInt8](repeating: 0, count: 160 * 160 * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(data: &pixelData, width: 160, height: 160, bitsPerComponent: 8, bytesPerRow: 4 * 160, space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        ctx?.draw(cgImage, in: CGRect(x: 0, y: 0, width: 160, height: 160))
        
        var floatPixels: [Double] = []
        floatPixels.reserveCapacity(160 * 160 * 3)
        
        for i in 0..<(160 * 160) {
            let offset = i * 4
            floatPixels.append(Double(pixelData[offset]))
            floatPixels.append(Double(pixelData[offset+1]))
            floatPixels.append(Double(pixelData[offset+2]))
        }
        
        let sum = floatPixels.reduce(0, +)
        let mean = sum / Double(floatPixels.count)
        
        var stdSum = 0.0
        for i in 0..<floatPixels.count {
            floatPixels[i] -= mean
            stdSum += floatPixels[i] * floatPixels[i]
        }
        let std = sqrt(stdSum / Double(floatPixels.count))
        let std_adj = max(std, 1.0 / sqrt(Double(floatPixels.count)))
        
        for i in 0..<floatPixels.count {
            multiArray[i] = NSNumber(value: Float32(floatPixels[i] / std_adj))
        }
        
        let inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "input_1"
        let outputName = model.modelDescription.outputDescriptionsByName.keys.first ?? "Bottleneck_BatchNorm"
        guard let featureProvider = try? MLDictionaryFeatureProvider(dictionary: [inputName: multiArray]),
              let prediction = try? model.prediction(from: featureProvider),
              let embeddings = prediction.featureValue(for: outputName)?.multiArrayValue else {
            return []
        }
        
        var vector: [Float] = []
        let count = embeddings.count
        var l2Norm: Float = 0.0
        
        for i in 0..<count {
            let val = embeddings[i].floatValue
            vector.append(val)
            l2Norm += val * val
        }
        
        l2Norm = sqrt(l2Norm)
        if l2Norm > 0 {
            for i in 0..<count {
                vector[i] /= l2Norm
            }
        }
        
        return vector
    }
}

// MARK: - UI Views

struct ContentView: View {
    @StateObject private var cameraService = CameraService()
    @State private var showingAddFaceAlert = false
    @State private var newFaceName = ""
    @State private var showingImagePicker = false
    @State private var showingPeopleList = false
    @State private var showingSettings = false
    
    @State private var backgrounds: [BackgroundImage] = DatabaseManager.shared.backgrounds
    
    @State private var showFaceMask = true
    
    var body: some View {
        ZStack {
            Color(UIColor.systemBackground).edgesIgnoringSafeArea(.all)
            
            VStack(spacing: 20) {
                // Header
                HStack {
                    Text("MultiFace")
                        .font(.system(size: 28, weight: .bold, design: .rounded))
                        .foregroundColor(.primary)
                    
                    Spacer()
                    
                    Button(action: {
                        withAnimation { showFaceMask.toggle() }
                    }) {
                        Image(systemName: showFaceMask ? "face.dashed" : "face.dashed.fill")
                            .font(.title2)
                            .foregroundColor(showFaceMask ? .blue : .gray)
                            .padding(10)
                            .background(Color(UIColor.secondarySystemBackground))
                            .clipShape(Circle())
                            .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                    }
                    
                    Button(action: { showingPeopleList = true }) {
                        Image(systemName: "person.2.fill")
                            .font(.title2)
                            .foregroundColor(.blue)
                            .padding(10)
                            .background(Color(UIColor.secondarySystemBackground))
                            .clipShape(Circle())
                            .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                    }
                    
                    Button(action: { showingSettings = true }) {
                        Image(systemName: "gearshape.fill")
                            .font(.title2)
                            .foregroundColor(.blue)
                            .padding(10)
                            .background(Color(UIColor.secondarySystemBackground))
                            .clipShape(Circle())
                            .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                    }
                }
                .padding(.horizontal)
                .padding(.top, 10)
                
                // Main Video Area
                ZStack {
                    if let cgImage = cameraService.processedFrame {
                        Image(decorative: cgImage, scale: 1.0, orientation: .up)
                            .resizable()
                            .scaledToFill()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .clipped()
                            .overlay(
                                GeometryReader { geo in
                                    if showFaceMask {
                                        // Draw Tracking Boxes
                                        ForEach(cameraService.trackedFaces) { face in
                                            let w = face.rect.width * geo.size.width
                                            let h = face.rect.height * geo.size.height
                                            let x = face.rect.origin.x * geo.size.width
                                            let y = face.rect.origin.y * geo.size.height
                                            
                                            FaceBoxView(face: face, width: w, height: h)
                                            .position(x: x + w/2, y: y + h/2)
                                        }
                                    }
                                }
                            )
                    } else {
                        Color(UIColor.secondarySystemBackground)
                            .overlay(
                                VStack {
                                    ProgressView()
                                    Text("Загрузка камеры...").foregroundColor(.secondary).padding(.top)
                                }
                            )
                    }
                    
                    VStack {
                        Spacer()
                        Button(action: {
                            if cameraService.trackedFaces.contains(where: { $0.name == "Person X" }) {
                                cameraService.isPaused = true
                                showingAddFaceAlert = true
                            }
                        }) {
                            HStack {
                                Image(systemName: "person.crop.circle.badge.plus")
                                Text("Добавить лицо")
                            }
                            .font(.headline)
                            .foregroundColor(.white)
                            .padding(.horizontal, 24)
                            .padding(.vertical, 14)
                            .background(
                                LinearGradient(gradient: Gradient(colors: [Color.blue, Color.purple]), startPoint: .leading, endPoint: .trailing)
                            )
                            .clipShape(Capsule())
                            .shadow(color: Color.blue.opacity(0.3), radius: 10, x: 0, y: 5)
                        }
                        .padding(.bottom, 20)
                        .opacity(cameraService.trackedFaces.contains(where: { $0.name == "Person X" }) ? 1.0 : 0.0)
                        .animation(.easeInOut, value: cameraService.trackedFaces.contains(where: { $0.name == "Person X" }))
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: 500)
                .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
                .shadow(color: Color.black.opacity(0.1), radius: 15, x: 0, y: 8)
                .padding(.horizontal)
                
                // Backgrounds Carousel
                VStack(alignment: .leading) {
                    Text("Фоны")
                        .font(.headline)
                        .foregroundColor(.primary)
                        .padding(.horizontal)
                    
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 16) {
                            // Original (No Background)
                            Button(action: {
                                withAnimation { cameraService.currentBackgroundId = nil }
                            }) {
                                ZStack {
                                    Color(UIColor.secondarySystemBackground)
                                    Text("Оригинал")
                                        .font(.caption)
                                        .fontWeight(.medium)
                                        .foregroundColor(.primary)
                                }
                                .frame(width: 80, height: 80)
                                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                                .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                                        .stroke(cameraService.currentBackgroundId == nil ? Color.blue : Color.clear, lineWidth: 3)
                                )
                            }
                            
                            // Custom Backgrounds
                            ForEach(backgrounds) { bg in
                                if let uiImage = UIImage(data: bg.imageData) {
                                    Button(action: {
                                        withAnimation { cameraService.currentBackgroundId = bg.id }
                                    }) {
                                        ZStack(alignment: .topTrailing) {
                                            Image(uiImage: uiImage)
                                                .resizable()
                                                .scaledToFill()
                                                .frame(width: 80, height: 80)
                                                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                                            
                                            // Delete button
                                            Button(action: {
                                                withAnimation {
                                                    DatabaseManager.shared.removeBackground(id: bg.id)
                                                    backgrounds = DatabaseManager.shared.backgrounds
                                                    if cameraService.currentBackgroundId == bg.id {
                                                        cameraService.currentBackgroundId = nil
                                                    }
                                                }
                                            }) {
                                                Image(systemName: "xmark.circle.fill")
                                                    .font(.system(size: 14))
                                                    .foregroundColor(.red)
                                                    .background(Color.white.clipShape(Circle()))
                                                    .padding(6)
                                            }
                                        }
                                        .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                                .stroke(cameraService.currentBackgroundId == bg.id ? Color.blue : Color.clear, lineWidth: 3)
                                        )
                                    }
                                }
                            }
                            
                            // Add Button
                            Button(action: {
                                showingImagePicker = true
                            }) {
                                ZStack {
                                    Color.blue.opacity(0.1)
                                    Image(systemName: "plus")
                                        .font(.title2)
                                        .foregroundColor(.blue)
                                }
                                .frame(width: 80, height: 80)
                                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                                .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                                        .stroke(Color.blue.opacity(0.5), style: StrokeStyle(lineWidth: 2, dash: [6]))
                                )
                            }
                        }
                        .padding(.horizontal)
                        .padding(.bottom, 10)
                    }
                }
                
                Spacer()
            }
        }
        .onAppear {
            cameraService.start()
            backgrounds = DatabaseManager.shared.backgrounds
        }
        .onDisappear {
            cameraService.stop()
        }
        .sheet(isPresented: $showingImagePicker) {
            ImagePicker(image: Binding(
                get: { nil },
                set: { newImage in
                    if let img = newImage {
                        DatabaseManager.shared.addBackground(image: img)
                        backgrounds = DatabaseManager.shared.backgrounds
                    }
                }
            ))
        }
        .alert("Имя человека", isPresented: $showingAddFaceAlert) {
            TextField("Имя", text: $newFaceName)
            Button("Сохранить") {
                if !newFaceName.isEmpty {
                    if let face = cameraService.trackedFaces.first(where: { $0.name == "Person X" }) {
                        DatabaseManager.shared.savePerson(name: newFaceName, vector: face.currentVector)
                    }
                    newFaceName = ""
                }
                cameraService.isPaused = false
            }
            Button("Отмена", role: .cancel) {
                cameraService.isPaused = false
            }
        }
        .sheet(isPresented: $showingPeopleList) {
            PeopleListView()
        }
        .sheet(isPresented: $showingSettings) {
            SettingsView()
        }
    }
}

struct PeopleListView: View {
    @Environment(\.presentationMode) var presentationMode
    @State private var people: [SavedPerson] = DatabaseManager.shared.people
    
    var body: some View {
        NavigationView {
            ZStack {
                Color(UIColor.systemGroupedBackground).edgesIgnoringSafeArea(.all)
                
                if people.isEmpty {
                    VStack(spacing: 24) {
                        Image(systemName: "person.crop.circle.badge.questionmark")
                            .font(.system(size: 80))
                            .foregroundColor(.gray.opacity(0.5))
                            .shadow(color: Color.black.opacity(0.05), radius: 10, x: 0, y: 5)
                        
                        VStack(spacing: 8) {
                            Text("База пуста")
                                .font(.title2)
                                .fontWeight(.bold)
                                .foregroundColor(.primary)
                            
                            Text("Добавьте первое лицо\nна главном экране")
                                .font(.subheadline)
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 40)
                        }
                    }
                } else {
                    List {
                        ForEach(people) { person in
                            HStack {
                                Image(systemName: "person.circle.fill")
                                    .font(.title2)
                                    .foregroundColor(.blue)
                                Text(person.name)
                                    .font(.headline)
                            }
                            .padding(.vertical, 4)
                        }
                        .onDelete { indexSet in
                            for index in indexSet {
                                DatabaseManager.shared.removePerson(id: people[index].id)
                            }
                            people = DatabaseManager.shared.people
                        }
                    }
                }
            }
            .navigationTitle("Сохраненные лица")
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Готово") {
                        presentationMode.wrappedValue.dismiss()
                    }
                }
            }
        }
    }
}

struct FaceBoxView: View {
    let face: TrackedFace
    let width: CGFloat
    let height: CGFloat
    
    @State private var isPulsing = false
    
    var body: some View {
        let isUnknown = face.name == "Person X"
        let color = isUnknown ? Color.red : Color.green
        
        VStack(spacing: 4) {
            Text(face.name)
                .font(.caption)
                .fontWeight(.bold)
                .foregroundColor(.white)
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .background(color.opacity(0.8))
                .cornerRadius(6)
            
            ZStack {
                // Top Left
                Path { path in
                    path.move(to: CGPoint(x: 0, y: height * 0.2))
                    path.addLine(to: CGPoint(x: 0, y: 0))
                    path.addLine(to: CGPoint(x: width * 0.2, y: 0))
                }
                .stroke(color, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
                
                // Top Right
                Path { path in
                    path.move(to: CGPoint(x: width * 0.8, y: 0))
                    path.addLine(to: CGPoint(x: width, y: 0))
                    path.addLine(to: CGPoint(x: width, y: height * 0.2))
                }
                .stroke(color, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
                
                // Bottom Left
                Path { path in
                    path.move(to: CGPoint(x: 0, y: height * 0.8))
                    path.addLine(to: CGPoint(x: 0, y: height))
                    path.addLine(to: CGPoint(x: width * 0.2, y: height))
                }
                .stroke(color, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
                
                // Bottom Right
                Path { path in
                    path.move(to: CGPoint(x: width, y: height * 0.8))
                    path.addLine(to: CGPoint(x: width, y: height))
                    path.addLine(to: CGPoint(x: width * 0.8, y: height))
                }
                .stroke(color, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
            }
            .frame(width: width, height: height)
            .scaleEffect(isUnknown && isPulsing ? 1.05 : 1.0)
            .opacity(isUnknown && isPulsing ? 0.6 : 1.0)
            .onAppear {
                if isUnknown {
                    withAnimation(Animation.easeInOut(duration: 0.8).repeatForever(autoreverses: true)) {
                        isPulsing = true
                    }
                }
            }
            .onChange(of: isUnknown) { unknown in
                if unknown {
                    withAnimation(Animation.easeInOut(duration: 0.8).repeatForever(autoreverses: true)) {
                        isPulsing = true
                    }
                } else {
                    withAnimation {
                        isPulsing = false
                    }
                }
            }
        }
    }
}

// MARK: - Image Picker

struct ImagePicker: UIViewControllerRepresentable {
    @Environment(\.presentationMode) var presentationMode
    @Binding var image: UIImage?

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration()
        config.filter = .images
        let picker = PHPickerViewController(configuration: config)
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) {}

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    class Coordinator: NSObject, PHPickerViewControllerDelegate {
        let parent: ImagePicker

        init(_ parent: ImagePicker) {
            self.parent = parent
        }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            parent.presentationMode.wrappedValue.dismiss()

            guard let provider = results.first?.itemProvider else { return }

            if provider.canLoadObject(ofClass: UIImage.self) {
                provider.loadObject(ofClass: UIImage.self) { image, _ in
                    if let uiImage = image as? UIImage {
                        let fixedImage = uiImage.fixedOrientation()
                        DispatchQueue.main.async {
                            self.parent.image = fixedImage
                        }
                    }
                }
            }
        }
    }
}

extension UIImage {
    func fixedOrientation() -> UIImage {
        if imageOrientation == .up { return self }
        UIGraphicsBeginImageContextWithOptions(size, false, scale)
        draw(in: CGRect(origin: .zero, size: size))
        let normalizedImage = UIGraphicsGetImageFromCurrentImageContext()!
        UIGraphicsEndImageContext()
        return normalizedImage
    }
}

// MARK: - Settings View

struct SettingsView: View {
    @Environment(\.presentationMode) var presentationMode
    @ObservedObject var settings = AppSettings.shared
    
    var body: some View {
        NavigationView {
            Form {
                Section(header: Text("Параметры распознавания"), footer: Text("Определяет, насколько строго алгоритм сравнивает лица. Меньше значение — строже (меньше ложных срабатываний, но может не узнать вас). Больше значение — мягче (узнает всегда, но может перепутать людей).")) {
                    VStack(alignment: .leading) {
                        Text("Порог совпадения: \(settings.recognitionThreshold, specifier: "%.2f")")
                            .font(.headline)
                        Slider(value: $settings.recognitionThreshold, in: 0.5...2.0, step: 0.05)
                    }
                }
                
                Section(header: Text("Сглаживание движений"), footer: Text("Определяет, насколько сильно усредняются данные о лице между кадрами. Значение ближе к 0 делает трекинг более плавным и устойчивым к шумам, но более медленным при резких изменениях.")) {
                    VStack(alignment: .leading) {
                        Text("Альфа сглаживания: \(settings.vectorSmoothingAlpha, specifier: "%.2f")")
                            .font(.headline)
                        Slider(value: $settings.vectorSmoothingAlpha, in: 0.05...1.0, step: 0.05)
                    }
                }
                
                Section(header: Text("Захват лица (Отступ)"), footer: Text("Определяет, сколько пространства вокруг лица (волосы, подбородок) захватывается для нейросети. 20% (0.20) — стандарт для FaceNet.")) {
                    VStack(alignment: .leading) {
                        Text("Отступ (Margin): \(settings.cropMargin, specifier: "%.2f")")
                            .font(.headline)
                        Slider(value: $settings.cropMargin, in: 0.0...0.5, step: 0.05)
                    }
                }
                
                Section {
                    Button(action: {
                        withAnimation {
                            settings.resetToDefaults()
                        }
                    }) {
                        HStack {
                            Spacer()
                            Text("Сбросить по умолчанию")
                                .fontWeight(.bold)
                                .foregroundColor(.red)
                            Spacer()
                        }
                    }
                }
            }
            .navigationTitle("Настройки")
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Готово") {
                        presentationMode.wrappedValue.dismiss()
                    }
                }
            }
        }
    }
}
