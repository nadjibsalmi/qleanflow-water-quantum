import type { MetadataRoute } from "next";

// TODO: replace with the real deployed domain before going live (keep in sync with layout.tsx).
const siteUrl = "https://qleanflow-water-quantum.example.com";

export default function sitemap(): MetadataRoute.Sitemap {
  const routes = ["", "/about", "/methodology", "/model", "/regions"];

  return routes.map((route) => ({
    url: `${siteUrl}${route}`,
    lastModified: new Date(),
  }));
}
