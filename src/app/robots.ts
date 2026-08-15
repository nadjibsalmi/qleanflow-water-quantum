import type { MetadataRoute } from "next";

// TODO: replace with the real deployed domain before going live (keep in sync with layout.tsx).
const siteUrl = "https://qleanflow-water-quantum.example.com";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: {
      userAgent: "*",
      allow: "/",
    },
    sitemap: `${siteUrl}/sitemap.xml`,
  };
}
