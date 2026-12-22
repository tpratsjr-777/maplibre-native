#pragma once

#include <mln/shaders/color_relief_layer_ubo.hpp>
#include <mln/shaders/shader_source.hpp>
#include <mln/shaders/mtl/shader_program.hpp>

namespace mln {
namespace shaders {

constexpr auto colorReliefShaderPrelude = R"(

enum {
    idColorReliefDrawableUBO = idDrawableReservedVertexOnlyUBO,
    idColorReliefTilePropsUBO = drawableReservedUBOCount,
    idColorReliefEvaluatedPropsUBO,
    colorReliefUBOCount
};

struct alignas(16) ColorReliefDrawableUBO {
    /*  0 */ float4x4 matrix;
    /* 64 */
};
static_assert(sizeof(ColorReliefDrawableUBO) == 4 * 16, "wrong size");

struct alignas(16) ColorReliefTilePropsUBO {
    /*  0 */ float4 unpack;
    /* 16 */ float2 dimension;
    /* 24 */ int32_t color_ramp_size;
    /* 28 */ float pad_tile0;
    /* 32 */
};
static_assert(sizeof(ColorReliefTilePropsUBO) == 2 * 16, "wrong size");

struct alignas(16) ColorReliefEvaluatedPropsUBO {
    /*  0 */ float opacity;
    /*  4 */ float pad_eval0;
    /*  8 */ float pad_eval1;
    /* 12 */ float pad_eval2;
    /* 16 */
};
static_assert(sizeof(ColorReliefEvaluatedPropsUBO) == 16, "wrong size");

)";

template <>
struct ShaderSource<BuiltIn::ColorReliefShader, gfx::Backend::Type::Metal> {
    static constexpr auto name = "ColorReliefShader";
    static constexpr auto vertexMainFunction = "vertexMain";
    static constexpr auto fragmentMainFunction = "fragmentMain";

    static const std::array<AttributeInfo, 2> attributes;
    static constexpr std::array<AttributeInfo, 0> instanceAttributes{};
    static const std::array<TextureInfo, 3> textures;

    static constexpr auto prelude = colorReliefShaderPrelude;
    static constexpr auto source = R"(

struct VertexStage {
    short2 pos [[attribute(0)]];
    short2 texture_pos [[attribute(1)]];
};

struct FragmentStage {
    float4 position [[position, invariant]];
    float2 pos;
};

FragmentStage vertex vertexMain(thread const VertexStage vertx [[stage_in]],
                                device const uint32_t& uboIndex [[buffer(idGlobalUBOIndex)]],
                                device const GlobalPaintParamsUBO& paintParams [[buffer(idGlobalPaintParamsUBO)]],
                                device const ColorReliefDrawableUBO* drawableVector [[buffer(idColorReliefDrawableUBO)]],
                                device const ColorReliefTilePropsUBO* tilePropsVector [[buffer(idColorReliefTilePropsUBO)]]) {

    device const ColorReliefDrawableUBO& drawable = drawableVector[uboIndex];
    device const ColorReliefTilePropsUBO& tileProps = tilePropsVector[uboIndex];

    float4 rawPosition = drawable.matrix * float4(float2(vertx.pos), 0, 1);
    const float4 position = apply_drape_transform(rawPosition, drawable.matrix, paintParams.drape_tile);

    // Calculate texture coordinate
    float2 epsilon = 2.0 / tileProps.dimension;
    float scale = (tileProps.dimension.x - 4.0) / tileProps.dimension.x;
    float2 pos = (float2(vertx.pos) / 8192.0) * scale + epsilon;

    // Handle poles (use vertx.pos, not texture_pos, to match GLSL a_pos)
    if (float(vertx.pos.y) < -32767.5) pos.y = 0.0;
    if (float(vertx.pos.y) > 32766.5) pos.y = 1.0;

    return {
        .position    = position,
        .pos         = pos,
    };
}

// Function to convert terrain-RGB encoded elevation value to meters, from one DEM texel read
// without filtering (texel indices, not normalized coordinates).
float getElevationTexel(int2 texel, texture2d<float, access::sample> image, float4 unpack) {
    float4 data = image.read(uint2(texel)) * 255.0;
    data.a = -1.0;
    return dot(data, unpack);
}

// Function to get the elevation value at a specific color ramp stop
float getElevationStop(int stop, int color_ramp_size, texture2d<float, access::sample> elevationStops, sampler elevation_sampler) {
    // Elevation stops are plain float values, stored in the R channel. One texel per stop
    // in a single row, and this shader interpolates between stops itself, so read() the
    // exact index rather than sampling.
    return elevationStops.read(uint2(stop, 0)).r;
}

// Function to get the color value at a specific color ramp stop
float4 getColorStop(int stop, int color_ramp_size, texture2d<float, access::sample> colorStops, sampler color_sampler) {
    return colorStops.read(uint2(stop, 0));
}

// Color of the ramp at one elevation (premultiplied, like the color stops: mln::Color is premultiplied).
float4 getRampColor(float el,
                    int color_ramp_size,
                    texture2d<float, access::sample> elevationStops,
                    sampler elevation_stops_sampler,
                    texture2d<float, access::sample> colorStops,
                    sampler color_stops_sampler) {
    // Binary search to find surrounding elevation stops (l and r indices)
    int r = color_ramp_size - 1;
    int l = 0;

    while (r - l > 1) {
        int m = (r + l) / 2;
        float el_m = getElevationStop(m, color_ramp_size, elevationStops, elevation_stops_sampler);

        if (el < el_m) {
            r = m;
        } else {
            l = m;
        }
    }

    // Get the elevation values and colors at the stops
    float el_l = getElevationStop(l, color_ramp_size, elevationStops, elevation_stops_sampler);
    float el_r = getElevationStop(r, color_ramp_size, elevationStops, elevation_stops_sampler);

    float4 color_l = getColorStop(l, color_ramp_size, colorStops, color_stops_sampler);
    float4 color_r = getColorStop(r, color_ramp_size, colorStops, color_stops_sampler);

    // Interpolate color based on elevation
    // Guard against division by zero when el_r == el_l
    float denom = el_r - el_l;
    float t = (abs(denom) < 0.0001) ? 0.0 : clamp((el - el_l) / denom, 0.0, 1.0);

    return mix(color_l, color_r, t);
}

half4 fragment fragmentMain(FragmentStage in [[stage_in]],
                            device const uint32_t& uboIndex [[buffer(idGlobalUBOIndex)]],
                            device const ColorReliefTilePropsUBO* tilePropsVector [[buffer(idColorReliefTilePropsUBO)]],
                            device const ColorReliefEvaluatedPropsUBO& props [[buffer(idColorReliefEvaluatedPropsUBO)]],
                            texture2d<float, access::sample> image [[texture(0)]],
                            texture2d<float, access::sample> elevationStops [[texture(1)]],
                            texture2d<float, access::sample> colorStops [[texture(2)]],
                            sampler image_sampler [[sampler(0)]],
                            sampler elevation_stops_sampler [[sampler(1)]],
                            sampler color_stops_sampler [[sampler(2)]]) {
#if defined(OVERDRAW_INSPECTOR)
    return half4(1.0);
#endif

    device const ColorReliefTilePropsUBO& tileProps = tilePropsVector[uboIndex];

    // Bilinear filter done by hand. The DEM texture is shared and keeps its linear filter
    // (hillshade, terrain), so the four neighbouring texels are read unfiltered here, with the
    // same footprint as the hardware linear filter with clamp-to-edge: texel centres at
    // (i + 0.5) / size, indices clamped to the texture. The 2 px DEM border holds the
    // neighbouring tiles' data, so tile edges blend across tiles exactly as before.
    // Real texture size (= tileProps.dimension, the DEM stride), as the hardware filter uses.
    const int2 size = int2(image.get_width(), image.get_height());
    const float2 f = in.pos * float2(size) - 0.5;
    const float2 f0 = floor(f);
    const float2 w = f - f0;
    const int2 maxIndex = size - 1;
    const int2 i00 = clamp(int2(f0), int2(0), maxIndex);
    const int2 i11 = clamp(int2(f0) + 1, int2(0), maxIndex);
    const int2 i10 = int2(i11.x, i00.y);
    const int2 i01 = int2(i00.x, i11.y);

    const float el00 = getElevationTexel(i00, image, tileProps.unpack);
    const float el10 = getElevationTexel(i10, image, tileProps.unpack);
    const float el01 = getElevationTexel(i01, image, tileProps.unpack);
    const float el11 = getElevationTexel(i11, image, tileProps.unpack);

    const float4 c00 = getRampColor(el00, tileProps.color_ramp_size, elevationStops, elevation_stops_sampler,
                                    colorStops, color_stops_sampler);
    const float4 c10 = getRampColor(el10, tileProps.color_ramp_size, elevationStops, elevation_stops_sampler,
                                    colorStops, color_stops_sampler);
    const float4 c01 = getRampColor(el01, tileProps.color_ramp_size, elevationStops, elevation_stops_sampler,
                                    colorStops, color_stops_sampler);
    const float4 c11 = getRampColor(el11, tileProps.color_ramp_size, elevationStops, elevation_stops_sampler,
                                    colorStops, color_stops_sampler);

    float4 color;
    if (min(min(c00.a, c10.a), min(c01.a, c11.a)) >= 0.999) {
        // All four texels map to opaque colors: interpolate the ELEVATION and go through the
        // ramp once, as with a filtered read. Contours inside the data stay sharp when
        // overzoomed.
        const float el = mix(mix(el00, el10, w.x), mix(el01, el11, w.x), w.y);
        color = getRampColor(el, tileProps.color_ramp_size, elevationStops, elevation_stops_sampler,
                             colorStops, color_stops_sampler);
    } else {
        // Some texel maps to a (partly) transparent color, e.g. a "no data" value: interpolate
        // the four premultiplied COLORS instead. Interpolating the elevation there would run
        // through every stop between the two values and draw 1 px stripes of unrelated colors.
        color = mix(mix(c00, c10, w.x), mix(c01, c11, w.x), w.y);
    }
    color *= props.opacity;
    return half4(color);
}
)";
};

} // namespace shaders
} // namespace mln
