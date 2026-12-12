"use client";

import { useEffect } from "react";

const svgNS = "http://www.w3.org/2000/svg";

// Encode the inward normal of the rounded rim as red/green displacement.
// The flat center leaves the backdrop in place. Text remains on a separate layer.
function lens(width: number, height: number, radius: number, id: string) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d")!;
  const pixels = context.createImageData(width, height);
  const rim = Math.min(26, radius * 0.65);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = x - Math.max(radius, Math.min(x, width - radius));
      const dy = y - Math.max(radius, Math.min(y, height - radius));
      const length = Math.hypot(dx, dy);
      const depth = Math.max(0, radius - length);
      const bend = 126 * Math.max(0, 1 - depth / rim) ** 2 / (length || 1);
      const pos = (y * width + x) * 4;
      pixels.data[pos] = 128 - dx * bend;
      pixels.data[pos + 1] = 128 - dy * bend;
      pixels.data[pos + 3] = 255;
    }
  }
  context.putImageData(pixels, 0, 0);
  const filter = document.createElementNS(svgNS, "filter");
  filter.id = id;
  filter.setAttribute("color-interpolation-filters", "sRGB");
  const map = document.createElementNS(svgNS, "feImage");
  map.setAttribute("href", canvas.toDataURL());
  map.setAttribute("width", "100%");
  map.setAttribute("height", "100%");
  map.setAttribute("result", "map");
  const warp = document.createElementNS(svgNS, "feDisplacementMap");
  warp.setAttribute("in", "SourceGraphic");
  warp.setAttribute("in2", "map");
  warp.setAttribute("xChannelSelector", "R");
  warp.setAttribute("yChannelSelector", "G");
  warp.setAttribute("scale", String(rim * 1.6));
  filter.append(map, warp);
  return filter;
}

export function useGlass(hasClip: boolean) {
  useEffect(() => {
    const defs = document.createElementNS(svgNS, "svg");
    defs.setAttribute("aria-hidden", "true");
    defs.style.cssText = "position:fixed;width:0;height:0;pointer-events:none";
    document.body.append(defs);
    const elements = Array.from(document.querySelectorAll<HTMLElement>(".drop,.primary,.secondary,.round"));
    const observer = new ResizeObserver(entries => {
      for (const {target} of entries) {
        const el = target as HTMLElement;
        const w = el.offsetWidth, h = el.offsetHeight;
        if (!w || !h) continue;
        const radius = Math.min(w/2, h/2, parseFloat(getComputedStyle(el).borderTopLeftRadius));
        const id = "lens-" + elements.indexOf(el);
        defs.querySelector("#"+id)?.remove();
        defs.append(lens(w,h,radius,id));
        el.style.setProperty("--lens", "url(#"+id+")");
      }
    });
    function track(event: PointerEvent) {
      const el = event.currentTarget as HTMLElement;
      const rect = el.getBoundingClientRect();
      el.style.setProperty("--glint", ((event.clientX - rect.left) / rect.width) * 100 + "%");
    }
    for (const el of elements) {
      observer.observe(el);
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
        el.addEventListener("pointermove", track);
    }
    return () => {
      observer.disconnect();
      defs.remove();
      for (const el of elements) el.removeEventListener("pointermove", track);
    };
  }, [hasClip]);
}
