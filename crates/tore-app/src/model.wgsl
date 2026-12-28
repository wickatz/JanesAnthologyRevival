// Detailed exterior models (model_renderer.rs), docs/spec/detailed-models.md.
// Appended to the world shader: its scene, palette and lighting apply.
@group(2) @binding(0) var skins:texture_2d_array<f32>;
@group(2) @binding(1) var skin_sampler:sampler;
struct ModelIn {
 @location(0) position:vec3<f32>, @location(1) normal:vec3<f32>, @location(2) uv:vec2<f32>, @location(3) skin:f32,
 // Baked shade in rgb, share of the engine's heat in a.
 @location(4) shade:vec4<f32>,
 // The part's matrix to the render origin, then heat and the two palette greys.
 @location(5) x:vec4<f32>, @location(6) y:vec4<f32>, @location(7) z:vec4<f32>, @location(8) look:vec4<f32>
}
struct ModelOut {
 @builtin(position) @invariant clip:vec4<f32>, @location(0) uv:vec2<f32>, @location(1) @interpolate(flat) skin:i32,
 @location(2) shade:vec4<f32>, @location(3) normal:vec3<f32>, @location(4) direction:vec3<f32>,
 @location(5) altitude:f32, @location(6) heat:f32,
 // The weather's effect on paint: paint*gain+haze.
 @location(7) gain:vec3<f32>, @location(8) haze:vec3<f32>,
 // Where the paint is on the model (feet: right, forward, up), which way it
 // faces there, and the strength of its panel lines.
 @location(9) at:vec3<f32>, @location(10) face:vec3<f32>, @location(11) @interpolate(flat) panels:f32
}
fn model_place(in:ModelIn)->vec3<f32> {
 let p=vec4<f32>(in.position,1.0);
 return vec3<f32>(dot(in.x,p),dot(in.y,p),dot(in.z,p));
}
@vertex fn model_vertex(in:ModelIn)->ModelOut {
 let position=model_place(in);
 let p=position-scene.local_eye.xyz;
 let z=dot(p,scene.forward.xyz);
 let f=1.7320508*scene.up.w;
 var out:ModelOut;
 out.clip=vec4<f32>(dot(p,scene.right.xyz)*f/scene.eye.w,dot(p,scene.up.xyz)*f,world_depth_clip(z),z);
 out.uv=in.uv;out.skin=i32(floor(in.skin));out.shade=in.shade;
 out.normal=vec3<f32>(dot(in.x.xyz,in.normal),dot(in.y.xyz,in.normal),dot(in.z.xyz,in.normal));
 out.direction=p;out.altitude=position.y+scene.origin.y;out.heat=in.look.x*in.shade.a;
 // Imported art is remapped through the weather's palette tables. Paint in
 // full color follows the line through what those do to a dark and a light grey.

 let size=length(in.x.xyz);
 out.at=in.position*size;out.face=in.normal;out.panels=select(0.0,in.look.w,fract(in.skin)>0.25);
 let rows=ray_rows(length(p),out.altitude);
 let dark=u32(in.look.y);let light=u32(in.look.z);
 let dark_base=shade(dark,base_row()).rgb;let light_base=shade(light,base_row()).rgb;
 let dark_now=remap_color(dark,rows);let light_now=remap_color(light,rows);
 out.gain=clamp((light_now-dark_now)/max(light_base-dark_base,vec3<f32>(0.01)),vec3<f32>(0.0),vec3<f32>(1.5));
 out.haze=max(dark_now-dark_base*out.gain,vec3<f32>(0.0));
 return out;
}
fn model_normal(in:ModelOut)->vec3<f32> {
 let n=in.normal*inverseSqrt(max(dot(in.normal,in.normal),0.00000001));
 let facet=surface_normal(in.direction);
 return select(n,-n,dot(n,facet)<0.0);
}
fn panel_hash(p:vec2<f32>)->f32 {return fract(sin(dot(p,vec2<f32>(127.1,311.7)))*43758.5453);}
// Panel seams, fasteners and wear on otherwise plain paint: `q` runs along and
// across the airframe in feet, `wide` is a pixel there. Returns a factor on the
// paint. Seams narrower than a pixel fade instead of shimmering.
fn panel_lines(q:vec2<f32>,wide:vec2<f32>)->f32 {
 let row=floor(q.y/1.9);
 let panel_length=2.6+2.2*panel_hash(vec2<f32>(row,3.0));
 let along=q.x/panel_length+panel_hash(vec2<f32>(row,7.0));
 let column=floor(along);
 let edge=vec2<f32>(min(fract(along),1.0-fract(along))*panel_length,min(fract(q.y/1.9),1.0-fract(q.y/1.9))*1.9);
 let half_seam=0.014;
 let cover=clamp((vec2<f32>(half_seam)+wide*0.5-edge)/max(wide,vec2<f32>(0.0001)),vec2<f32>(0.0),vec2<f32>(1.0))*min(vec2<f32>(1.0),2.0*half_seam/max(wide,vec2<f32>(0.0001)));
 let seam=max(cover.x,cover.y);
 // Fasteners every third of a foot along each seam.
 let near=1.0-smoothstep(0.02,0.07,max(wide.x,wide.y));
 let pitch=0.32;
 let a=vec2<f32>((fract(q.x/pitch)-0.5)*pitch,edge.y-0.075);
 let b=vec2<f32>((fract(q.y/pitch)-0.5)*pitch,edge.x-0.075);
 let rivet=near*(1.0-smoothstep(0.012,0.024,min(length(a),length(b))));
 let tone=(panel_hash(vec2<f32>(column,row))-0.5)*0.10;
 // Grime behind each seam, drawn aft by the airflow.
 let streak=panel_hash(vec2<f32>(floor(q.y*7.0),column))*(1.0-smoothstep(0.0,0.35,fract(along)))*0.10;
 return (1.0+tone-streak)*(1.0-0.55*seam)*(1.0-0.30*rivet);
}
fn panel_paint(at:vec3<f32>,face:vec3<f32>)->f32 {
 let wide=fwidth(at);
 let f=abs(face);
 let level=panel_lines(vec2<f32>(at.y,at.x+0.95),max(wide.yx,vec2<f32>(0.0001)));
 let side=panel_lines(vec2<f32>(at.y,at.z+0.4),max(wide.yz,vec2<f32>(0.0001)));
 let ahead=smoothstep(0.75,0.9,f.y);
 return mix(select(side,level,f.z>f.x),1.0,ahead);
}
fn model_color(in:ModelOut,normal:vec3<f32>)->vec3<f32> {
 let skin=textureSample(skins,skin_sampler,in.uv,max(in.skin,0)).rgb;
 // The shade is stored as its square root; skin -1 is plain material.
 let paint=select(skin,vec3<f32>(1.0),in.skin<0)*in.shade.rgb*in.shade.rgb*mix(1.0,panel_paint(in.at,in.face),in.panels);
 let distance=length(in.direction);
 if thermal_on() {
  var seen:VertexOut;
  seen.layer=0.0;seen.heat=1.5;seen.distance=distance;
  return thermal_grey(max(thermal_object(seen,paint,normal),thermal_air(in.heat,distance)));
 }
 var color=surface_color(paint*in.gain+in.haze,in.direction,normal,true,normal,paint);
 // Hot metal inside a burning engine gives its own light.
 let glow=in.heat*in.heat;
 color=mix(color,mix(vec3<f32>(0.55,0.05,0.01),vec3<f32>(1.0,0.55,0.22),glow),clamp(glow*1.1,0.0,0.95));
 return aerial_perspective(color,in.direction,in.altitude);
}
@fragment fn model_fragment(in:ModelOut)->@location(0) vec4<f32> {
 return vec4<f32>(model_color(in,model_normal(in)),1.0);
}
@fragment fn model_glass_fragment(in:ModelOut)->@location(0) vec4<f32> {
 let normal=model_normal(in);
 // Smears are drawn afterwards, or they would hide the canopy behind them.
 if in.shade.a>0.004 {discard;}
 let view=normalize(-in.direction);
 let edge=pow(1.0-clamp(dot(normal,view),0.0,1.0),3.0);
 return vec4<f32>(model_color(in,normal),mix(0.38,0.85,edge));
}
// Glass with a heat share is the smear of a turning blade, that opaque.
@fragment fn model_smear_fragment(in:ModelOut)->@location(0) vec4<f32> {
 var smear=in;
 smear.heat=0.0;
 let color=model_color(smear,model_normal(in));
 if in.shade.a<=0.004 {discard;}
 return vec4<f32>(color,in.shade.a);
}
@vertex fn model_shadow_vertex0(in:ModelIn)->@builtin(position) vec4<f32> {return vec4<f32>(shadow_project(model_place(in)-scene.local_eye.xyz,0),1.0);}
@vertex fn model_shadow_vertex1(in:ModelIn)->@builtin(position) vec4<f32> {return vec4<f32>(shadow_project(model_place(in)-scene.local_eye.xyz,1),1.0);}
@vertex fn model_shadow_vertex2(in:ModelIn)->@builtin(position) vec4<f32> {return vec4<f32>(shadow_project(model_place(in)-scene.local_eye.xyz,2),1.0);}
