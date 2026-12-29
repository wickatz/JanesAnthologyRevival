//! Draws detailed exterior models from meshes that stay on the graphics card.
//!
//! The aircraft vertex stream carries only where each part goes
//! ([`crate::detailed_model::placements`]); the mesh and its skins are uploaded
//! once per aircraft type. See docs/spec/detailed-models.md.
use crate::{
    detailed_model::{Model, PLACEMENT_LAYER, STORE_LAYER, VERTEX_BYTES, placements},
    gpu_setup::NamedSteps as _,
};
use std::{ops::Range, sync::Arc};
use wgpu::util::DeviceExt as _;

/// Three matrix rows, then heat, the palette greys and the panel lines' strength.
const INSTANCE_FLOATS: usize = 16;

struct GpuModel {
    source: Arc<Model>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    skins: wgpu::BindGroup,
}
/// The placed parts of one aircraft batch: its exterior, then its stores.
pub struct Batch([Option<Placed>; 2]);
const LAYERS: [f32; 2] = [PLACEMENT_LAYER, STORE_LAYER];
/// Room for this many parts before the buffer grows: ownship updates within a
/// frame cannot grow it.
const ROOM: usize = 256;
/// The placed parts of one model.
struct Placed {
    model: Arc<GpuModel>,
    instances: wgpu::Buffer,
    /// A part and its instances.
    draws: Vec<(usize, Range<u32>)>,
}
impl Batch {
    pub fn of(&self, models: [Option<&Arc<Model>>; 2]) -> bool {
        self.0
            .iter()
            .zip(models)
            .all(|(own, model)| match (own, model) {
                (Some(own), Some(model)) => Arc::ptr_eq(&own.model.source, model),
                (own, model) => own.is_none() && model.is_none(),
            })
    }
    /// Another empty batch of the same models.
    pub fn sibling(&self, device: &wgpu::Device) -> Self {
        Self(
            self.0
                .each_ref()
                .map(|own| own.as_ref().map(|own| Placed::new(device, &own.model))),
        )
    }
    /// Take the placements from a batch's vertices. Without a device the
    /// instances must fit the buffer; extra ones are not drawn.
    pub fn update(&mut self, device: Option<&wgpu::Device>, queue: &wgpu::Queue, vertices: &[f32]) {
        for (own, layer) in self.0.iter_mut().zip(LAYERS) {
            if let Some(own) = own {
                own.update(device, queue, vertices, layer);
            }
        }
    }
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, glass: bool, skins: bool) {
        for own in self.0.iter().flatten() {
            own.draw(pass, glass, skins);
        }
    }
}
impl Placed {
    fn new(device: &wgpu::Device, model: &Arc<GpuModel>) -> Self {
        Self {
            model: Arc::clone(model),
            instances: instance_buffer(device, model.source.parts.len().max(ROOM)),
            draws: Vec::new(),
        }
    }
    fn update(
        &mut self,
        device: Option<&wgpu::Device>,
        queue: &wgpu::Queue,
        vertices: &[f32],
        layer: f32,
    ) {
        let mut placed: Vec<_> = placements(vertices, layer).collect();
        placed.sort_by_key(|p| p.part);
        let capacity = self.instances.size() as usize / (INSTANCE_FLOATS * 4);
        if placed.len() > capacity {
            match device {
                Some(device) => {
                    self.instances = instance_buffer(device, placed.len().next_power_of_two());
                }
                None => placed.truncate(capacity),
            }
        }
        self.draws.clear();
        let mut data = Vec::with_capacity(placed.len() * INSTANCE_FLOATS);
        for (i, p) in placed.iter().enumerate() {
            let at = i as u32;
            match self.draws.last_mut() {
                Some((part, range)) if *part == p.part => range.end = at + 1,
                _ => self.draws.push((p.part, at..at + 1)),
            }
            data.extend_from_slice(p.matrix.as_flattened());
            let model = &self.model.source;
            let [dark, light] = model.greys.map(f32::from);
            data.extend([p.heat, dark, light, model.panels]);
        }
        crate::sim_renderer::write_floats(queue, &self.instances, 0, &data);
    }
    /// Shadow passes have no `skins`.
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, glass: bool, skins: bool) {
        if self.draws.is_empty() {
            return;
        }
        if skins {
            pass.set_bind_group(2, &self.model.skins, &[]);
        }
        pass.set_vertex_buffer(0, self.model.vertices.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(self.model.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (part, instances) in &self.draws {
            let Some(part) = self.model.source.parts.get(*part) else {
                continue;
            };
            let range = if glass { &part.glass } else { &part.opaque };
            if !range.is_empty() {
                crate::frame_log::count(crate::frame_log::Count::WorldDraws, 1);
                pass.draw_indexed(range.clone(), 0, instances.clone());
            }
        }
    }
}

fn instance_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Detailed model placements"),
        size: (count.max(1) * INSTANCE_FLOATS * 4) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

struct WorldPipelines {
    opaque: wgpu::RenderPipeline,
    glass_depth: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    smear: wgpu::RenderPipeline,
}
pub struct Renderer {
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    world: WorldPipelines,
    /// One a shadow cascade.
    shadow: [wgpu::RenderPipeline; 3],
    models: Vec<Arc<GpuModel>>,
}

fn buffers() -> [wgpu::VertexBufferLayout<'static>; 2] {
    const MESH: [wgpu::VertexAttribute; 5] =
        wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32,4=>Unorm8x4];
    const PLACE: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4];
    [
        wgpu::VertexBufferLayout {
            array_stride: VERTEX_BYTES as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &MESH,
        },
        wgpu::VertexBufferLayout {
            array_stride: INSTANCE_FLOATS as u64 * 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &PLACE,
        },
    ]
}

fn world_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
    layouts: &[&wgpu::BindGroupLayout],
) -> WorldPipelines {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Detailed model layout"),
        bind_group_layouts: layouts,
        push_constant_ranges: &[],
    });
    // Reversed depth, as the imported aircraft.
    let make = |label, fragment, blend, write_mask, depth_write_enabled, depth_compare| {
        device.named_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("model_vertex"),
                compilation_options: Default::default(),
                buffers: &buffers(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled,
                depth_compare,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        })
    };
    use wgpu::{ColorWrites, CompareFunction};
    WorldPipelines {
        opaque: make(
            "Detailed models",
            "model_fragment",
            None,
            ColorWrites::ALL,
            true,
            CompareFunction::Greater,
        ),
        // The nearest glass first, then its color once, as the imported canopy.
        glass_depth: make(
            "Detailed model nearest glass",
            "model_glass_fragment",
            None,
            ColorWrites::empty(),
            true,
            CompareFunction::Greater,
        ),
        glass: make(
            "Detailed model glass",
            "model_glass_fragment",
            Some(wgpu::BlendState::ALPHA_BLENDING),
            ColorWrites::ALL,
            false,
            CompareFunction::Equal,
        ),
        // Turning blades, which hide nothing behind them.
        smear: make(
            "Detailed model blade smears",
            "model_smear_fragment",
            Some(wgpu::BlendState::ALPHA_BLENDING),
            ColorWrites::ALL,
            false,
            CompareFunction::Greater,
        ),
    }
}

impl Renderer {
    /// `world` is the source of the shared world shader.
    pub fn new(
        device: &wgpu::Device,
        world: &str,
        format: wgpu::TextureFormat,
        samples: u32,
        material: &wgpu::BindGroupLayout,
        lighting: &crate::surface_lighting::SurfaceLighting,
    ) -> Self {
        let shader = device.named_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Detailed models"),
            source: wgpu::ShaderSource::Wgsl(source(world).into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Detailed model skins"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Detailed model skins"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let world = world_pipelines(
            device,
            &shader,
            format,
            samples,
            &[material, &lighting.layout, &layout],
        );
        let shadow = std::array::from_fn(|cascade| {
            let entry = format!("model_shadow_vertex{cascade}");
            device.named_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Detailed model shadow casters"),
                layout: Some(&lighting.caster_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(&entry),
                    compilation_options: Default::default(),
                    buffers: &buffers(),
                },
                fragment: None,
                primitive: Default::default(),
                // The object casters' bias (surface_lighting.rs).
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.,
                        clamp: 0.,
                    },
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        });
        Self {
            shader,
            layout,
            sampler,
            world,
            shadow,
            models: Vec::new(),
        }
    }
    /// Rebuild the world pipelines for a new sample count.
    pub fn rebuild(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        samples: u32,
        material: &wgpu::BindGroupLayout,
        lighting: &crate::surface_lighting::SurfaceLighting,
    ) {
        self.world = world_pipelines(
            device,
            &self.shader,
            format,
            samples,
            &[material, &lighting.layout, &self.layout],
        );
    }
    /// An empty batch of an exterior and the stores model, or `None` without
    /// either.
    pub fn batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sources: [Option<&Arc<Model>>; 2],
    ) -> Option<Batch> {
        sources.iter().any(Option::is_some).then(|| {
            Batch(sources.map(|source| {
                source.map(|source| Placed::new(device, &self.model(device, queue, source)))
            }))
        })
    }
    /// A model on the graphics card, uploaded on first use. Models no batch
    /// uses any more are freed.
    fn model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &Arc<Model>,
    ) -> Arc<GpuModel> {
        let known = self
            .models
            .iter()
            .find(|m| Arc::ptr_eq(&m.source, source))
            .cloned();
        known.unwrap_or_else(|| {
            self.models.retain(|m| Arc::strong_count(m) > 1);
            let model = Arc::new(self.upload(device, queue, source));
            self.models.push(Arc::clone(&model));
            model
        })
    }
    fn upload(&self, device: &wgpu::Device, queue: &wgpu::Queue, source: &Arc<Model>) -> GpuModel {
        let buffer = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let skins = &source.skins;
        let levels = skins.side.ilog2() + 1;
        let size = |side| wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: skins.count,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Detailed model skins"),
            size: size(skins.side),
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut smaller = Vec::new();
        let mut side = skins.side;
        for level in 0..levels {
            if level > 0 {
                let previous = if level == 1 { &skins.pixels } else { &smaller };
                smaller = halved(previous, side as usize);
                side /= 2;
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: level,
                    ..texture.as_image_copy()
                },
                if level == 0 { &skins.pixels } else { &smaller },
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: Some(side),
                },
                size(side),
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        GpuModel {
            vertices: buffer(
                "Detailed model vertices",
                &source.vertices,
                wgpu::BufferUsages::VERTEX,
            ),
            indices: buffer(
                "Detailed model indices",
                &source.indices,
                wgpu::BufferUsages::INDEX,
            ),
            skins: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Detailed model skins"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }),
            source: Arc::clone(source),
        }
    }
    /// Draws a batch's opaque parts. The caller has bound the lighting at 1.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, bind: &wgpu::BindGroup, batch: &Batch) {
        pass.set_pipeline(&self.world.opaque);
        pass.set_bind_group(0, bind, &[]);
        batch.draw(pass, false, true);
    }
    /// Draws a batch's glass, after everything opaque.
    pub fn draw_glass(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        bind: &wgpu::BindGroup,
        batch: &Batch,
    ) {
        for pipeline in [
            &self.world.glass_depth,
            &self.world.glass,
            &self.world.smear,
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            batch.draw(pass, true, true);
        }
    }
    /// Casts batches into the shadow maps.
    pub fn draw_shadows(
        &self,
        lighting: &crate::surface_lighting::SurfaceLighting,
        encoder: &mut wgpu::CommandEncoder,
        bind: &wgpu::BindGroup,
        batches: &[&Batch],
    ) {
        if batches
            .iter()
            .flat_map(|b| b.0.iter().flatten())
            .all(|own| own.draws.is_empty())
        {
            return;
        }
        lighting.draw_more(encoder, |pass, cascade| {
            pass.set_pipeline(&self.shadow[cascade]);
            pass.set_bind_group(0, bind, &[]);
            for batch in batches {
                batch.draw(pass, false, false);
            }
        });
    }
}

fn source(world: &str) -> String {
    format!("{world}\n{}", include_str!("model.wgsl"))
}

/// Square four-byte texels, any number of layers, at half the side.
fn halved(pixels: &[u8], side: usize) -> Vec<u8> {
    let half = side / 2;
    let mut out = Vec::with_capacity(pixels.len() / 4);
    for layer in pixels.chunks_exact(side * side * 4) {
        for y in 0..half {
            let rows = &layer[y * 2 * side * 4..(y * 2 + 2) * side * 4];
            let (top, bottom) = rows.split_at(side * 4);
            for (a, b) in top.chunks_exact(8).zip(bottom.chunks_exact(8)) {
                for c in 0..4 {
                    let sum = u16::from(a[c])
                        + u16::from(a[c + 4])
                        + u16::from(b[c])
                        + u16::from(b[c + 4]);
                    out.push(((sum + 2) / 4) as u8);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mips_average_each_layer_on_its_own() {
        let mut pixels = vec![0; 32];
        pixels[0] = 100;
        pixels[4] = 60;
        pixels[16..].fill(200);
        assert_eq!(halved(&pixels, 2), [40, 0, 0, 0, 200, 200, 200, 200]);
    }
    #[test]
    fn model_shader_is_valid_with_the_world_shader() {
        let module =
            wgpu::naga::front::wgsl::parse_str(&source(&crate::sim_renderer::world_shader()))
                .unwrap();
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }

    /// Renders the model file named by TORE_MODEL_PREVIEW (`folder stem`) over a
    /// flat synthetic ground, for looking at a model without retail data:
    /// TORE_MODEL_VIEWS holds `name yaw pitch feet control=value...` lines, each
    /// written to `name.ppm`.
    #[test]
    #[ignore = "requires a GPU adapter and a model"]
    #[allow(clippy::disallowed_methods)]
    fn gpu_model_preview() {
        crate::sim_renderer::graphics_tests::model_preview(
            &std::env::var("TORE_MODEL_PREVIEW").unwrap(),
            &std::env::var("TORE_MODEL_VIEWS").unwrap(),
        );
    }
}
