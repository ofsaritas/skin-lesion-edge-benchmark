from pathlib import Path
import os
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
JDK = next((TOOLS / "jdk").glob("*/bin/java.exe")).parent
ANDROID = TOOLS / "build-tools" / "android-14"
PLATFORM = TOOLS / "android.jar"
APK = ROOT / "VLI-Benchmark.apk"


def run(*args):
    subprocess.run([str(item) for item in args], check=True)


def main():
    with tempfile.TemporaryDirectory(prefix="vli-apk-", dir=ROOT) as temp:
        work = Path(temp)
        classes = work / "classes"
        dex = work / "dex"
        classes.mkdir()
        dex.mkdir()
        ort_jar = work / "ort.jar"
        base = work / "base.apk"
        aligned = work / "aligned.apk"
        with ZipFile(TOOLS / "ort.aar") as ort:
            ort_jar.write_bytes(ort.read("classes.jar"))
            run(JDK / "javac.exe", "--release", "8", "-encoding", "UTF-8", "-classpath",
                os.pathsep.join(map(str, (PLATFORM, ort_jar))), "-d", classes,
                ROOT / "src" / "BenchmarkActivity.java")
            run(JDK / "java.exe", "-cp", ANDROID / "lib" / "d8.jar", "com.android.tools.r8.D8",
                "--release", "--min-api", "24", "--lib", PLATFORM, "--output", dex,
                ort_jar, *classes.rglob("*.class"))
            run(ANDROID / "aapt2.exe", "link", "-I", PLATFORM, "--manifest",
                ROOT / "AndroidManifest.xml", "-A", ROOT / "assets", "-o", base)
            with ZipFile(base, "a", ZIP_DEFLATED) as apk:
                for f in dex.glob("*.dex"):
                    apk.write(f, f.name)
                for name in ort.namelist():
                    if name.startswith(("jni/arm64-v8a/", "jni/armeabi-v7a/")) and name.endswith(".so"):
                        apk.writestr("lib/" + name.removeprefix("jni/"), ort.read(name))
            run(ANDROID / "zipalign.exe", "-f", "4", base, aligned)
            key = work / "local-release.p12"
            run(JDK / "keytool.exe", "-genkeypair", "-keystore", key, "-storetype", "PKCS12",
                "-storepass", "vlibenchmark", "-keypass", "vlibenchmark", "-alias", "vli",
                "-dname", "CN=VLI Benchmark", "-keyalg", "RSA", "-keysize", "2048", "-validity", "3650")
            signer = ANDROID / "lib" / "apksigner.jar"
            run(JDK / "java.exe", "-jar", signer, "sign", "--ks", key, "--ks-pass", "pass:vlibenchmark",
                "--v4-signing-enabled", "false", "--out", APK, aligned)
            run(JDK / "java.exe", "-jar", signer, "verify", "--verbose", "--print-certs", APK)
            run(ANDROID / "zipalign.exe", "-c", "4", APK)
            run(ANDROID / "aapt2.exe", "dump", "badging", APK)


if __name__ == "__main__":
    main()

