import { type ReactNode } from "react";
import { cn } from "@/utils/cn";

export function Card({
  title,
  subtitle,
  children,
  className,
  headingClassName,
}: {
  title?: string;
  subtitle?: string;
  children: ReactNode;
  className?: string;
  headingClassName?: string;
}) {
  return (
    <div
      className={cn(
        "rounded-xl border border-surface-border bg-surface/40 p-5",
        className
      )}
    >
      {title && (
        <div className="mb-4">
          {/* h2, not h3: the page title is h1 (Header.tsx), so this keeps
              heading levels sequential for screen-reader navigation (WCAG 1.3.1). */}
          <h2 className={cn("text-sm font-semibold", headingClassName)}>{title}</h2>
          {subtitle && <p className="text-xs text-muted mt-0.5">{subtitle}</p>}
        </div>
      )}
      {children}
    </div>
  );
}
