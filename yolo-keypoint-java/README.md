# YOLO11 光斑中心检测 (Java 后端)

使用 Java + ONNX Runtime 加载 `best.onnx`（YOLO11 姿态/关键点模型），检测图像中光斑中心坐标。可作为 Java 后端模块替代原先的 C 动态库 / JNI 调用方式。

## 作为库集成（替代 C 动态库）

在业务项目的 `pom.xml` 中添加依赖：

```xml
<dependency>
    <groupId>com.yolo</groupId>
    <artifactId>yolo-keypoint-java</artifactId>
    <version>1.0.0</version>
</dependency>
```

若尚未安装到本地 Maven 仓库，先在项目目录执行 `mvn install`。

### 调用示例

```java
import com.yolo.SpotCenterDetector;
import com.yolo.SpotCenterResult;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.nio.file.Path;

// 构造时加载模型，可复用于多次检测
try (SpotCenterDetector detector = new SpotCenterDetector("path/to/best.onnx")) {
    BufferedImage image = ImageIO.read(Path.of("test.PNG").toFile());

    SpotCenterResult result = detector.detect(image);
    if (result.isDetected()) {
        double x = result.getX();           // 原图坐标
        double y = result.getY();
        float confidence = result.getConfidence();
        // 将 (x, y) 传给后续业务逻辑
    }

    // 也支持字节数组输入
    // SpotCenterResult result = detector.detect(imageBytes);
}
```

`SpotCenterDetector` 在构造时加载 ONNX 模型，后续多次调用 `detect()` 不会重复加载。并发调用时内部会串行化推理（ONNX Runtime session 非线程安全）。

## 输出格式说明

模型导出参数（来自 `export.py`）：

- `imgsz=320`
- `nms=True`
- `max_det=1`
- `conf=0.1`

ONNX 输出形状为 `(1, 1, 8)`，对应 **1 个检测框 + 1 个关键点**，字段顺序为：

| 索引 | 含义 | 说明 |
|------|------|------|
| 0-3 | x1, y1, x2, y2 | 检测框（xyxy，letterbox 320×320 坐标系） |
| 4 | confidence | 置信度 |
| 5 | class_id | 类别 ID |
| 6-7 | kpt_x, kpt_y | 关键点坐标（letterbox 320×320 坐标系） |

检测器使用索引 6、7 作为光斑中心，通过 letterbox 逆变换映射回原图坐标后返回。

## 环境要求

- JDK 17 或更高版本
- Maven 3.8+
- 模型文件 `best.onnx`（推理图片由调用方提供）

## 编译与运行 Demo

```powershell
cd C:\Users\zhaihao\Desktop\test\yolo-keypoint-java
mvn -q package
```

- **库 JAR**（供其他项目依赖）：`target\yolo-keypoint-java-1.0.0.jar`
- **可执行 Fat JAR**（含 ONNX Runtime，用于命令行演示）：`target\yolo-keypoint-java-1.0.0-all.jar`

```powershell
java -jar target\yolo-keypoint-java-1.0.0-all.jar
```

或指定数据目录（需包含 `best.onnx` 和 `test.PNG`）：

```powershell
java -jar target\yolo-keypoint-java-1.0.0-all.jar C:\Users\zhaihao\Desktop\test
```

Demo 运行成功后，会在 `test.PNG` 上绘制绿色十字线并覆盖保存。

安装到本地仓库：

```powershell
mvn install
```

## 项目结构

```
yolo-keypoint-java/
├── pom.xml
├── README.md
└── src/main/java/com/yolo/
    ├── SpotCenterDetector.java   # 核心检测 API（后端入口）
    ├── SpotCenterResult.java     # 检测结果 (x, y, confidence)
    ├── KeypointVisualizer.java   # Demo CLI（绘制十字线）
    ├── YoloPoseOutputParser.java # 解析 (1,1,8) 输出
    ├── LetterboxTransform.java   # letterbox 坐标逆变换
    └── ImageUtils.java           # 图像读写与预处理
```
