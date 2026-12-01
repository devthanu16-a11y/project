'use client';

import { useEffect, useRef } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

interface LeafletMapProps {
  latitude: number;
  longitude: number;
  locationName?: string;
  onLocationChange?: (lat: number, lon: number) => void;
  interactive?: boolean;
  hasMarker?: boolean;
  zoom?: number;
}

export default function LeafletMap({
  latitude,
  longitude,
  locationName = 'Plant Location',
  onLocationChange,
  interactive = false,
  hasMarker = true,
  zoom = 13,
}: LeafletMapProps) {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const markerRef = useRef<L.Marker | null>(null);

  useEffect(() => {
    if (!mapContainerRef.current) return;

    // Fix default Leaflet marker icon issue in Next.js / Webpack
    const defaultIcon = L.icon({
      iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
      iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
      shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
      iconSize: [25, 41],
      iconAnchor: [12, 41],
      popupAnchor: [1, -34],
      shadowSize: [41, 41],
    });

    if (!mapInstanceRef.current) {
      const map = L.map(mapContainerRef.current).setView([latitude, longitude], zoom);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors',
        maxZoom: 19,
      }).addTo(map);

      if (hasMarker) {
        const marker = L.marker([latitude, longitude], {
          icon: defaultIcon,
          draggable: interactive,
        }).addTo(map);
        marker.bindPopup(`<strong>${locationName}</strong><br/>${latitude.toFixed(5)}, ${longitude.toFixed(5)}`);
        if (interactive && onLocationChange) {
          marker.on('dragend', () => {
            const pos = marker.getLatLng();
            onLocationChange(pos.lat, pos.lng);
          });
        }
        markerRef.current = marker;
      }

      if (interactive && onLocationChange) {
        map.on('click', (e: L.LeafletMouseEvent) => {
          if (!markerRef.current) {
            const newMarker = L.marker(e.latlng, {
              icon: defaultIcon,
              draggable: true,
            }).addTo(map);
            newMarker.on('dragend', () => {
              const pos = newMarker.getLatLng();
              onLocationChange(pos.lat, pos.lng);
            });
            markerRef.current = newMarker;
          } else {
            markerRef.current.setLatLng(e.latlng);
          }
          onLocationChange(e.latlng.lat, e.latlng.lng);
        });
      }

      mapInstanceRef.current = map;
    } else {
      mapInstanceRef.current.setView([latitude, longitude], zoom);
      if (hasMarker) {
        if (!markerRef.current) {
          const marker = L.marker([latitude, longitude], {
            icon: defaultIcon,
            draggable: interactive,
          }).addTo(mapInstanceRef.current);
          if (interactive && onLocationChange) {
            marker.on('dragend', () => {
              const pos = marker.getLatLng();
              onLocationChange(pos.lat, pos.lng);
            });
          }
          markerRef.current = marker;
        } else {
          markerRef.current.setLatLng([latitude, longitude]);
        }
        markerRef.current.setPopupContent(
          `<strong>${locationName}</strong><br/>${latitude.toFixed(5)}, ${longitude.toFixed(5)}`
        );
      } else if (markerRef.current) {
        markerRef.current.remove();
        markerRef.current = null;
      }
    }

    return () => {
      // Optional cleanup if component unmounts
    };
  }, [latitude, longitude, locationName, interactive, onLocationChange, hasMarker, zoom]);

  // Clean up on component unmount
  useEffect(() => {
    return () => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
    };
  }, []);

  return (
    <div className="relative w-full h-64 rounded-xl overflow-hidden border border-slate-200 shadow-inner z-0">
      <div ref={mapContainerRef} className="w-full h-full" />
      {interactive && (
        <div className="absolute top-2 right-2 z-[400] bg-white/90 backdrop-blur px-2.5 py-1 rounded-md text-[11px] font-medium text-slate-700 shadow-sm border border-slate-200">
          💡 Click or drag marker to adjust location
        </div>
      )}
    </div>
  );
}
