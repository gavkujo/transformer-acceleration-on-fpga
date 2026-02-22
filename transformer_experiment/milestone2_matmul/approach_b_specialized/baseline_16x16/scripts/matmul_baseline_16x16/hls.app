<AutoPilot:project xmlns:AutoPilot="com.autoesl.autopilot.project" top="matmul" name="matmul_baseline_16x16" ideType="classic">
    <files>
        <file name="../hls/src/matmul.h" sc="0" tb="false" cflags="" csimflags="" blackbox="false"/>
        <file name="../hls/src/matmul.cpp" sc="0" tb="false" cflags="" csimflags="" blackbox="false"/>
        <file name="../../../hls/tb/matmul_tb.cpp" sc="0" tb="1" cflags="-Wno-unknown-pragmas" csimflags="" blackbox="false"/>
    </files>
    <solutions>
        <solution name="solution1" status=""/>
    </solutions>
    <Simulation argv="">
        <SimFlow name="csim" setup="false" optimizeCompile="false" clean="false" ldflags="" mflags=""/>
    </Simulation>
</AutoPilot:project>

